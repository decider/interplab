"""The shared GPU board and the warm-host hand-off (studygate/infra/gpu_board.py, gpu_handoff.py): CPU only.

The board remote is a local bare git repo, the Lambda API is mocked, and hosts are records in temp directories. The
cases: two claimers racing for the 6th slot, an expired claim, offer and take with a fingerprint match and mismatch,
the controller order during a hand-over, an offer that expires and releases, a push conflict and its retry, the money
split, and the opt-in hooks (nothing changes without STUDYGATE_GPU_BOARD).
"""
import json
import os
import subprocess
import threading
import time

import pytest

from studygate.exp import warm as W
from studygate.infra import gpu_board as GB
from studygate.infra import gpu_handoff as H
from studygate.infra import shared_host as SH


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def remote(tmp_path):
    p = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(p)], check=True)
    return str(p)


@pytest.fixture
def clock():
    return Clock()


def make_board(remote, tmp_path, slug, clock, **kw):
    return GB.Board(remote, slug, str(tmp_path / f"clone_{slug}"), now=clock, sleep=lambda s: None, **kw)


def live(n, prefix="i"):
    return [dict(id=f"{prefix}{i}", status="active", name=f"n{i}") for i in range(n)]


# ------------------------------------------------------------------------------------------------------ the count rule
def test_two_claimers_race_for_the_sixth_slot_and_only_one_wins(remote, tmp_path, clock):
    a, b = (make_board(remote, tmp_path, s, clock) for s in ("alpha", "beta"))
    rows, out = live(5), []

    def go(x):
        try:
            out.append(("ok", x.claim_launch("step", "h100", rows=rows)["claim_id"]))
        except GB.BoardRefused as e:
            out.append(("refused", str(e)))

    ts = [threading.Thread(target=go, args=(x,)) for x in (a, b)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(k for k, _ in out) == ["ok", "refused"], out
    assert "limit 6" in [v for k, v in out if k == "refused"][0]
    board = a.read()
    assert len(board["claims"]) == 1
    assert isinstance(GB.BoardRefused("x"), GB.GT.InstanceLimit)   # existing handlers still catch it


def test_sequential_claims_fill_to_six_then_refuse(remote, tmp_path, clock):
    a, b = (make_board(remote, tmp_path, s, clock) for s in ("alpha", "beta"))
    a.claim_launch("s1", rows=live(4))
    b.claim_launch("s2", rows=live(4))
    with pytest.raises(GB.BoardRefused):
        a.claim_launch("s3", rows=live(4))
    assert a.count(live(4))["total"] == 6


def test_an_expired_claim_is_ignored(remote, tmp_path, clock):
    a, b = (make_board(remote, tmp_path, s, clock) for s in ("alpha", "beta"))
    a.claim_launch("s1", ttl_s=60, rows=live(5))
    with pytest.raises(GB.BoardRefused):
        b.claim_launch("s2", rows=live(5))
    clock.t += 61
    assert b.count(live(5))["total"] == 5
    assert b.claim_launch("s2", rows=live(5))["step"] == "s2"     # the dead session's claim never blocks


def test_a_claim_is_not_counted_twice_once_lambda_shows_the_instance(remote, tmp_path, clock):
    a = make_board(remote, tmp_path, "alpha", clock)
    claim = a.claim_launch("s1", rows=live(4), launch_name="gpu-s1")
    rows = live(4) + [dict(id="new", status="booting", name="gpu-s1")]
    assert a.count(rows)["total"] == 5          # matched by name: one instance, not instance + claim
    a.record_instance(claim["claim_id"], "new", step="s1", gpu_type="h100", deadline_unix=clock.t + 3600)
    b = a.read()
    assert b["claims"] == [] and [i["instance_id"] for i in b["instances"]] == ["new"]
    assert a.count(rows)["total"] == 5
    assert a.release(instance_id="new") == 1 and a.read()["instances"] == []


def test_terminated_instances_do_not_count(remote, tmp_path, clock):
    a = make_board(remote, tmp_path, "alpha", clock)
    rows = live(5) + [dict(id="dead", status="terminated", name="x")]
    assert a.claim_launch("s", rows=rows)["step"] == "s"


def test_the_board_never_holds_a_secret_ip_or_link(remote, tmp_path, clock):
    a = make_board(remote, tmp_path, "alpha", clock)
    for bad in ("10.1.2.3", "https://x.lambda.example/?token=abc"):
        with pytest.raises(ValueError):
            a.claim_launch("s", rows=live(1), note=bad)
    with pytest.raises(ValueError):
        GB.check_public(dict(jupyter_token="x"))
    with pytest.raises(ValueError):
        GB.check_public(dict(a=[dict(ssh_key="x")]))
    assert not os.path.exists(str(tmp_path / "clone_alpha" / "board" / "alpha.json"))


# ------------------------------------------------------------------------------------------------------ git conflicts
def test_a_push_conflict_rereads_the_board_and_retries(remote, tmp_path, clock):
    a, b = (make_board(remote, tmp_path, s, clock) for s in ("alpha", "beta"))
    calls = []

    def mutate(own, others):
        calls.append(sorted(others))
        if len(calls) == 1:
            b.claim_launch("rival", rows=live(1))      # the board moves between our fetch and our push
        own["claims"].append(dict(claim_id="mine", step="x", created_at=clock.t, expires_at=clock.t + 99))

    a.update(mutate, "test")
    assert calls == [[], ["beta"]]                   # second try saw the rival's file
    assert a.conflicts == 1 and a.pushes == 1
    assert {c["claim_id"] for c in b.read()["claims"]} >= {"mine"} and len(b.read()["claims"]) == 2


def test_four_lost_pushes_end_in_an_error_with_backing_off_waits(remote, tmp_path, clock):
    waits = []
    rival = make_board(remote, tmp_path, "beta", clock)
    a = GB.Board(remote, "alpha", str(tmp_path / "ca"), now=clock, sleep=waits.append)

    def mutate(own, others):
        rival.claim_launch("r", rows=live(0), ttl_s=1000)
        rival.release(claim_id=None, instance_id="none")

    with pytest.raises(GB.BoardError, match="4 tries"):
        a.update(mutate, "test")
    assert waits == [0.5, 1.0, 2.0] and a.conflicts == 4


def test_a_write_that_changes_nothing_pushes_nothing(remote, tmp_path, clock):
    a = make_board(remote, tmp_path, "alpha", clock)
    a.release(claim_id="none")
    a.release(claim_id="none")
    assert a.pushes <= 1


# ------------------------------------------------------------------------------------------------------ hosts for hand-over
def tiny_host(tmp_path, name, run_id="shared-1", warm_s=600, clock=None, manifest=None):
    """A SharedHost record in a temp dir: an open Lambda-style host (no real instance)."""
    d = tmp_path / name
    host = SH.SharedHost(str(d), log=lambda *a: None)
    t = clock()
    sdir = d / "sessions" / "s"
    sdir.mkdir(parents=True)
    json.dump(dict(instance_id="inst-1", type="gpu_1x_h100_pcie", hourly_usd=3.0, launch_requested_unix=t - 3600,
                   deadline_unix=t + 4 * 3600), open(sdir / "receipt.json", "w"))
    host.put(dict(status="open", info=dict(backend="lambda", dir=str(sdir)), run_id=run_id, kind="lambda", max_minutes=300,
                  reserved_usd=20.0, hourly_usd=3.0, settings=dict(idle_minutes=15.0),
                  manifest=manifest or {"nm_shared.py": "aa", "runner.py": "bb"}, pins={"pins.torch": "2.6.0"}, chunk_mb=16.0))
    return host


@pytest.fixture(autouse=True)
def patched_hosts(monkeypatch):
    monkeypatch.setattr(SH.SharedHost, "alive", lambda self: True)
    monkeypatch.setattr(SH.SharedHost, "phase", lambda self: "shared_serving")
    monkeypatch.setattr(SH.SharedHost, "base_names", lambda self: ["queue_0001.json", "queue_0002.json"])
    monkeypatch.setattr(SH.SharedHost, "read_progress", lambda self: {"model": "Qwen/Qwen3-4B"})


class Watchers:
    """Who watches the host (a controller and a watchdog), recorded at every step, for the order test."""

    def __init__(self):
        self.offerer, self.taker, self.log, self.fail_confirm = True, False, [], False

    def snap(self, what):
        self.log.append((what, self.offerer, self.taker))
        assert self.offerer or self.taker, f"the host was unwatched at {what}"


class FakeAdapter(H.LambdaAdapter):
    kind = "lambda"

    def __init__(self, w, board_of_taker=None):
        self.w, self.board_of_taker, self.sleep = w, board_of_taker, lambda s: None

    def facts(self, host):
        r = host.lambda_receipt()
        return dict(instance_id=r["instance_id"], gpu_type=r["type"], hourly_usd=host.hourly_usd(),
                    launch_requested_unix=r["launch_requested_unix"], deadline_unix=host.deadline_unix(), model="Qwen/Qwen3-4B",
                    emulated=None)

    def attach(self, offer, host, *, reserved_usd, handoff_unix, deadline_unix=None):
        host.put(dict(H.host_record(offer, dict(backend="lambda", dir=host.dir), reserved_usd, handoff_unix), first_n=2))
        self.w.taker = True
        self.w.snap("taker_helpers_started")
        return dict(helpers={}, first_n=2)

    def confirm(self, host):
        self.w.snap("taker_confirmed")
        return (False, "watchdog is not running") if self.w.fail_confirm else (True, "ok")

    def rollback(self, host):
        self.w.taker = False
        self.w.snap("taker_rolled_back")

    def stop_helpers(self, host):
        assert self.w.taker, "the offerer stopped its controller before the taker's was up"
        board = self.board_of_taker()
        takes = [k for k in board.read(include_expired=True)["takes"] if k["state"] == "attached"]
        assert takes, "the offerer stopped its helpers before the taker's attached record was on the board"
        self.w.offerer = False
        self.w.snap("offerer_stopped")
        return {"controller": 1, "watchdog": 2}


def identity():
    return {"nm_shared.py": "aa", "runner.py": "bb"}, {"pins.torch": "2.6.0"}


def setup_offer(remote, tmp_path, clock, **kw):
    off = make_board(remote, tmp_path, "alpha", clock)
    tak = make_board(remote, tmp_path, "beta", clock)
    host = tiny_host(tmp_path, "host_a", clock=clock, **kw)
    w = Watchers()
    ad = FakeAdapter(w, lambda: off)
    offer = H.offer_host(off, host.dir, step="study-a", warm_until=clock.t + 900, adapter=ad, now=clock, host=host)
    return off, tak, host, w, ad, offer


# ------------------------------------------------------------------------------------------------------ offer and take
def test_offer_holds_the_facts_and_nothing_secret(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    seen = tak.offers()
    assert [o["offer_id"] for o in seen] == [offer["offer_id"]]
    o = seen[0]
    assert (o["instance_id"], o["gpu_type"], o["model"]) == ("inst-1", "gpu_1x_h100_pcie", "Qwen/Qwen3-4B")
    assert o["warm_until"] == clock.t + 900 and o["deadline_unix"] > clock.t and o["state"] == "offered"
    assert o["fingerprint"] == H.fingerprint(*identity())
    assert [i["instance_id"] for i in tak.read()["instances"]] == ["inst-1"]
    again = H.offer_host(off, host.dir, warm_until=clock.t + 800, adapter=ad, now=clock, host=host)
    assert again["offer_id"] == offer["offer_id"] and len(off.offers()) == 1      # idempotent: only renewed
    GB.check_public(off.read()["sessions"]["alpha"])


def test_a_matching_fingerprint_takes_the_offer_in_the_safe_order(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    tw = SH.SharedHost(str(tmp_path / "host_b"), log=lambda *a: None)
    acts = []

    def tick():
        acts.extend(H.serve_once(off, host.dir, adapter=ad, release=lambda *a: None, now=clock, host=host,
                                 registry=str(tmp_path / "reg_a.json")))

    out = H.take(tak, offer["offer_id"], tw.dir, reserved_usd=9.0, step="WS3", adapter=FakeAdapter(w), identity=identity(),
                 now=clock, sleep=lambda s: None, tick=tick, registry=str(tmp_path / "reg_b.json"), log=lambda *a: None)
    assert [a["did"] for a in acts if a["did"] in ("granted", "handed_off")] == ["granted", "handed_off"]
    # the host is never unwatched, and the offerer stops only after the taker's helpers are up and confirmed
    order = [e[0] for e in w.log]
    assert order == ["taker_helpers_started", "taker_confirmed", "offerer_stopped"], w.log
    assert w.log[0][1:] == (True, True) and w.log[-1][1:] == (False, True)
    assert out["offerer_confirmed"] and out["instance_id"] == "inst-1" and out["reserved_usd"] == 9.0
    # records: the taker's host.json, the offerer's handed_off, the board
    ts, os_ = tw.state(), host.state()
    assert ts["status"] == "open" and ts["taken_from"] == offer["offer_id"] and ts["first_n"] == 2
    assert os_["status"] == "handed_off" and os_["handed_off_unix"] == out["handoff_unix"] == ts["taken_unix"]
    assert W.read(str(tmp_path / "reg_b.json"))[0]["dir"] == tw.dir
    b = off.read(include_expired=True)
    assert b["offers"][0]["state"] == "handed_off" and b["offers"][0]["handoff_at"] == out["handoff_unix"]
    assert [i["session"] for i in b["instances"]] == ["beta"]        # the instance now belongs to the taker


def test_a_mismatching_fingerprint_is_refused_with_reasons_and_nothing_starts(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    other = ({"nm_shared.py": "zz", "runner.py": "bb", "extra.py": "cc"}, {"pins.torch": "2.7.0"})
    with pytest.raises(H.TakeRefused) as e:                      # exact only (wide=False)
        H.take(tak, offer["offer_id"], str(tmp_path / "host_b"), reserved_usd=5.0, step="x", adapter=FakeAdapter(w),
               identity=other, now=clock, log=lambda *a: None, wide=False)
    msg = str(e.value)
    assert "nm_shared.py: differs" in msg and "extra.py: not on the offered host" in msg and "pins.torch" in msg
    with pytest.raises(H.TakeRefused) as e:                      # wide is the default: pins and core files still block
        H.take(tak, offer["offer_id"], str(tmp_path / "host_b"), reserved_usd=5.0, step="x", adapter=FakeAdapter(w),
               identity=other, now=clock, log=lambda *a: None)
    msg = str(e.value)
    assert "core host file differs" in msg and "pins.torch" in msg and "extra.py" not in msg
    assert tak.read(include_expired=True)["takes"] == [] and not w.taker
    assert not os.path.exists(str(tmp_path / "host_b" / "host.json"))


def test_other_refusals_too_little_time_no_reservation_own_offer(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    kw = dict(adapter=FakeAdapter(w), identity=identity(), now=clock, log=lambda *a: None)
    with pytest.raises(H.TakeRefused, match="this session made"):
        H.take(off, offer["offer_id"], str(tmp_path / "h1"), reserved_usd=5, step="x", **kw)
    with pytest.raises(H.TakeRefused, match="reserved"):
        H.take(tak, offer["offer_id"], str(tmp_path / "h2"), reserved_usd=0, step="x", **kw)
    clock.t += 800
    with pytest.raises(H.TakeRefused, match="warm window"):
        H.take(tak, offer["offer_id"], str(tmp_path / "h3"), reserved_usd=5, step="x", **kw)


def test_two_takers_the_earliest_claim_wins_the_other_is_refused(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    t2 = make_board(remote, tmp_path, "gamma", clock)
    t2.put_take(offer["offer_id"], state="claimed", fingerprint=offer["fingerprint"], claimed_at=clock.t + 5)
    tak.put_take(offer["offer_id"], state="claimed", fingerprint=offer["fingerprint"], claimed_at=clock.t + 1)
    acts = H.serve_once(off, host.dir, adapter=ad, now=clock, host=host)
    assert acts == [dict(offer=offer["offer_id"], did="granted", to="beta")]
    with pytest.raises(H.TakeRefused, match="is granted"):
        H.take(t2, offer["offer_id"], str(tmp_path / "h2"), reserved_usd=5, step="x", adapter=FakeAdapter(w),
               identity=identity(), now=clock, wait_s=10, sleep=lambda s: None, log=lambda *a: None)


def test_a_claim_with_another_fingerprint_is_never_granted(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    tak.put_take(offer["offer_id"], state="claimed", fingerprint="0" * 64, claimed_at=clock.t)
    assert H.serve_once(off, host.dir, adapter=ad, now=clock, host=host) == []


def test_a_taker_that_cannot_confirm_leaves_the_offerer_watching_and_the_offer_open(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    w.fail_confirm = True
    tw = tmp_path / "host_b"

    def tick():
        H.serve_once(off, host.dir, adapter=ad, release=lambda *a: None, now=clock, host=host)

    with pytest.raises(H.TakeRefused, match="could not attach: watchdog"):
        H.take(tak, offer["offer_id"], str(tw), reserved_usd=5, step="x", adapter=FakeAdapter(w), identity=identity(), now=clock,
               sleep=lambda s: None, tick=tick, log=lambda *a: None)
    assert w.offerer and not w.taker and host.state()["status"] == "open"        # never unwatched
    acts = H.serve_once(off, host.dir, adapter=ad, now=clock, host=host)
    assert [a["did"] for a in acts] == ["grant lapsed -> offered"]
    assert off.offers()[0]["state"] == "offered"                                   # open for the next taker


def test_a_grant_the_taker_never_uses_lapses(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    tak.put_take(offer["offer_id"], state="claimed", fingerprint=offer["fingerprint"], claimed_at=clock.t)
    assert H.serve_once(off, host.dir, adapter=ad, now=clock, host=host)[0]["did"] == "granted"
    clock.t += H.GRANT_TTL_S + 1
    assert H.serve_once(off, host.dir, adapter=ad, now=clock, host=host)[0]["did"] == "grant lapsed -> offered"
    assert w.offerer


def test_an_offer_nobody_takes_expires_and_falls_back_to_the_release(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    released = []
    assert H.serve_once(off, host.dir, adapter=ad, release=lambda *a: released.append(a), now=clock, host=host) == []
    clock.t += 901
    acts = H.serve_once(off, host.dir, adapter=ad, release=lambda d, r, log: released.append(d), now=clock, host=host)
    assert [a["did"] for a in acts] == ["expired", "released"] and released == [host.dir]
    assert off.offers() == [] and off.offers(states=("expired",), include_expired=True)[0]["offer_id"] == offer["offer_id"]
    with pytest.raises(H.TakeRefused, match="not on the board|expired"):
        H.take(tak, offer["offer_id"], str(tmp_path / "hb"), reserved_usd=5, step="x", adapter=FakeAdapter(w),
               identity=identity(), now=clock, log=lambda *a: None)


def test_own_study_attaching_withdraws_an_open_offer(remote, tmp_path, clock, monkeypatch):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    monkeypatch.setattr(SH.SharedHost, "lambda_receipt", lambda self: {"instance_id": "inst-1"})
    H.guard_attach(off, host)
    assert off.offers() == [] and off.offers(states=("withdrawn",), include_expired=True)[0]["why"] == "own study attached"


def test_guard_attach_stops_a_study_when_the_host_is_granted(remote, tmp_path, clock, monkeypatch):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    monkeypatch.setattr(SH.SharedHost, "lambda_receipt", lambda self: {"instance_id": "inst-1"})
    tak.put_take(offer["offer_id"], state="claimed", fingerprint=offer["fingerprint"], claimed_at=clock.t)
    H.serve_once(off, host.dir, adapter=ad, now=clock, host=host)
    with pytest.raises(SystemExit, match="granted to beta"):
        H.guard_attach(off, host)


def test_serve_ignores_offers_of_an_older_host_in_the_same_dir(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    st = host.state()
    st["run_id"] = "shared-2"
    host.put(st)
    clock.t += 5000
    assert H.serve_once(off, host.dir, adapter=ad, now=clock, host=host) == []


# ------------------------------------------------------------------------------------------------------ money
def test_both_sides_receipts_split_the_host_cost_at_the_handoff_instant(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    tw = SH.SharedHost(str(tmp_path / "host_b"), log=lambda *a: None)

    def tick():
        H.serve_once(off, host.dir, adapter=ad, release=lambda *a: None, now=clock, host=host, registry=str(tmp_path / "r.json"))

    out = H.take(tak, offer["offer_id"], tw.dir, reserved_usd=9.0, step="WS3", adapter=FakeAdapter(w), identity=identity(),
                 now=clock, sleep=lambda s: None, tick=tick, registry=str(tmp_path / "r2.json"), log=lambda *a: None)
    Hh = out["handoff_unix"]
    launch = clock.t - 3600
    mine = H.receipt_lines(off, host.dir, offer["offer_id"])
    assert mine["role"] == "offerer" and mine["handoff_unix"] == Hh
    assert mine["total_usd"] == pytest.approx((Hh - launch) / 3600 * 3.0, abs=1e-4) and mine["check"]["ok"]
    # the taker closes 20 minutes later; its host.json gets the receipt the way SharedHost.close records it
    st = tw.state()
    st.update(status="closed", receipt=dict(seconds=1200.0, cost_usd=1.0))
    tw.put(st)
    theirs = H.receipt_lines(tak, tw.dir, offer["offer_id"])
    assert theirs["role"] == "taker" and theirs["total_usd"] == pytest.approx(1.0)
    whole = (Hh + 1200 - launch) / 3600 * 3.0
    assert abs(mine["total_usd"] + theirs["total_usd"] - whole) <= 2e-4        # one instant, no gap, no overlap


def test_slot_numbers_split_between_the_two_sides(tmp_path, monkeypatch):
    host = SH.SharedHost(str(tmp_path / "h"), log=lambda *a: None)
    host.put(dict(status="open", run_id="r", info={}))
    monkeypatch.setattr(SH.SharedHost, "base_names", lambda self: [f"queue_{n:04d}.json" for n in (1, 2, 3, 4)])
    monkeypatch.setattr(SH.SharedHost, "read_doc", lambda self, name: None)
    assert [r["n"] for r in host.queue()] == [1, 2, 3, 4]
    host.put(dict(status="handed_off", run_id="r", info={}, last_n=2))
    assert [r["n"] for r in host.queue()] == [1, 2]
    host.put(dict(status="open", run_id="r", info={}, first_n=2))
    assert [r["n"] for r in host.queue()] == [3, 4]


# ------------------------------------------------------------------------------------------------------ Lambda re-attach
def test_lambda_attach_needs_only_the_api_and_puts_no_credential_anywhere(remote, tmp_path, clock, monkeypatch):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    secret = "jup-token-SECRET"
    listing = [dict(id="inst-1", status="active", name="gpu-x", ip="203.0.113.7", jupyter_url="https://j.example/lab",
                    jupyter_token=secret, instance_type=dict(name="gpu_1x_h100_pcie"), region=dict(name="us-west-1"))]
    api_calls, started = [], []

    def api(method, path, body=None, timeout=60):
        api_calls.append((method, path))
        return {"data": listing}

    def start(sdir, max_usd, helpers, log):
        started.append((sdir, max_usd))
        return dict(controller=os.getpid(), watchdog=os.getpid(), fetch=os.getpid())

    lad = H.LambdaAdapter(api=api, start=start, settle_s=0, sleep=lambda s: None, log=lambda *a: None)
    tw = SH.SharedHost(str(tmp_path / "host_b"), log=lambda *a: None)
    H_ = clock.t + 30
    got = lad.attach(offer, tw, reserved_usd=7.5, handoff_unix=H_)
    st = tw.state()
    r = json.load(open(os.path.join(st["info"]["dir"], "receipt.json")))
    assert r["instance_id"] == "inst-1" and r["launch_requested_unix"] == H_ and r["deadline_unix"] == offer["deadline_unix"]
    assert r["hourly_usd"] == 3.0 and r["rebuilt_from"] == f"handoff:{offer['offer_id']}"
    assert started == [(st["info"]["dir"], 7.5)] and got["first_n"] == 2 and st["first_n"] == 2
    assert st["taken_unix"] == H_ and st["reserved_usd"] == 7.5 and st["status"] == "open"
    assert ("GET", "/instances") in api_calls and all(m == "GET" for m, _ in api_calls)    # read-only
    ok, why = lad.confirm(tw)
    assert ok, why
    # no credential, IP or link in any file the hand-over wrote, nor on the board
    for root, _, files in os.walk(tw.dir):
        for f in files:
            text = open(os.path.join(root, f), errors="replace").read()
            assert secret not in text and "203.0.113.7" not in text and "j.example" not in text, f
    assert secret not in json.dumps(off.read(include_expired=True))


def test_lambda_attach_refuses_an_instance_that_is_gone(remote, tmp_path, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    lad = H.LambdaAdapter(api=lambda *a, **k: {"data": []}, start=lambda *a: {}, settle_s=0, sleep=lambda s: None)
    with pytest.raises(SystemExit, match="not live"):
        lad.attach(offer, SH.SharedHost(str(tmp_path / "hb"), log=lambda *a: None), reserved_usd=5, handoff_unix=clock.t)


def test_confirm_fails_when_a_helper_is_down_or_jupyter_is_silent(tmp_path, monkeypatch, clock):
    tw = SH.SharedHost(str(tmp_path / "hb"), log=lambda *a: None)
    sdir = tmp_path / "hb" / "sessions" / "s"
    sdir.mkdir(parents=True)
    json.dump(dict(instance_id="inst-1"), open(sdir / "receipt.json", "w"))
    tw.put(dict(status="open", info=dict(backend="lambda", dir=str(sdir)), run_id="r", helpers=dict(controller=os.getpid(), watchdog=0)))
    api = lambda *a, **k: {"data": [dict(id="inst-1", status="active")]}   # noqa: E731
    lad = H.LambdaAdapter(api=api, start=lambda *a: {}, settle_s=0, sleep=lambda s: None)
    assert lad.confirm(tw) == (False, "watchdog is not running")
    tw.put(dict(tw.state(), helpers=dict(controller=os.getpid(), watchdog=os.getpid())))
    assert lad.confirm(tw)[0]
    monkeypatch.setattr(SH.SharedHost, "phase", lambda self: None)
    assert lad.confirm(tw) == (False, "Jupyter did not answer")


# ------------------------------------------------------------------------------------------------------ opt-in hooks
def test_nothing_changes_when_the_board_is_switched_off(monkeypatch, tmp_path):
    monkeypatch.setenv(GB.ENV_BOARD, "off")
    assert not GB.enabled() and GB.from_env() is None and GB.board_or_none() is None
    from studygate.infra import gpu_transport as GT
    monkeypatch.setattr("studygate.infra.lambda_session.api", lambda *a, **k: {"data": live(3) + [dict(id="t", status="terminated")]})
    monkeypatch.setattr(GB, "board_or_none", lambda *a, **k: pytest.fail("the board was touched"))
    assert GT.live_instance_count() == 3
    reg = str(tmp_path / "reg.json")
    W.register(dict(dir=str(tmp_path / "x"), instance_id="inst-1", until=1, since=0), reg)
    assert W.unregister(str(tmp_path / "x"), reg) is True


def test_from_env_checks_the_slug_and_resolves_origin(monkeypatch, tmp_path, remote):
    monkeypatch.setenv(GB.ENV_BOARD, remote)
    monkeypatch.setenv(GB.ENV_SESSION, "Bad Slug")
    with pytest.raises(GB.BoardError, match="slug"):
        GB.from_env()
    monkeypatch.setenv(GB.ENV_SESSION, "alpha")
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "clone"))
    b = GB.from_env()
    assert b.session == "alpha" and b.remote == remote and b.branch == "gpu-board"
    monkeypatch.setenv(GB.ENV_BOARD, "origin")
    monkeypatch.setattr(GB, "origin_url", lambda: remote)
    assert GB.from_env().remote == remote


def test_the_board_is_off_by_default_and_on_when_the_variable_is_set(monkeypatch, tmp_path, remote):
    monkeypatch.delenv(GB.ENV_BOARD, raising=False)
    monkeypatch.delenv(GB.ENV_SESSION, raising=False)
    monkeypatch.delenv("STUDYGATE_TEST", raising=False)
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "clone"))
    monkeypatch.setenv(GB.ENV_REMOTE_SESSION, "session_abc")
    monkeypatch.setattr(GB, "origin_url", lambda: pytest.fail("origin was looked up while the board is off"))
    assert not GB.enabled() and GB.from_env() is None                      # nothing set: off, and no git remote is read
    for word in ("", "  "):                                                # an empty value is not a switch
        monkeypatch.setenv(GB.ENV_BOARD, word)
        assert not GB.enabled() and GB.from_env() is None
    for word in ("off", "0", "False", "NO", "none"):                       # an off word: off, read at call time
        monkeypatch.setenv(GB.ENV_BOARD, word)
        assert not GB.enabled() and GB.from_env() is None
    monkeypatch.setenv(GB.ENV_BOARD, remote)                               # a remote named: on, no restart needed
    assert GB.enabled()
    b = GB.from_env()
    assert b.remote == remote and b.session == GB.auto_session() and b.session.startswith("cc-")
    monkeypatch.setattr(GB, "origin_url", lambda: remote)
    for word in ("origin", "1", "on", "TRUE", "yes"):                      # "origin" or an on word: this checkout's origin
        monkeypatch.setenv(GB.ENV_BOARD, word)
        assert GB.from_env().remote == remote
    monkeypatch.setattr(GB, "origin_url", lambda: None)                    # no origin remote: a clear error, not silence
    with pytest.raises(GB.BoardError, match="origin"):
        GB.from_env()


def test_a_test_run_never_reaches_origin_by_default(monkeypatch):
    monkeypatch.delenv(GB.ENV_BOARD, raising=False)
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    monkeypatch.setattr(GB, "origin_url", lambda: pytest.fail("origin was looked up under STUDYGATE_TEST"))
    assert not GB.enabled() and GB.from_env() is None
    monkeypatch.setenv(GB.ENV_BOARD, "/some/local/bare")                   # a named board still works in tests
    assert GB.enabled()


def test_the_automatic_session_slug_is_stable_and_valid(monkeypatch, tmp_path):
    monkeypatch.delenv(GB.ENV_REMOTE_SESSION, raising=False)
    monkeypatch.setattr(GB, "_git_common_dir", lambda: str(tmp_path / "gitdir"))
    first = GB.auto_session()
    assert GB.SLUG_RE.match(first) and first == GB.auto_session()          # stored once, the same on every call
    assert (tmp_path / "gitdir" / "gpu_board_session").read_text().strip() == first
    monkeypatch.setenv(GB.ENV_REMOTE_SESSION, "session_01ABC")             # the container's id wins, hashed
    a = GB.auto_session()
    assert a != first and GB.SLUG_RE.match(a) and "session_01ABC".lower() not in a
    monkeypatch.setenv(GB.ENV_REMOTE_SESSION, "session_02XYZ")
    assert GB.auto_session() != a


def test_live_instance_count_adds_other_sessions_claims_when_on(monkeypatch, tmp_path, remote, clock):
    other = make_board(remote, tmp_path, "beta", clock)
    other.claim_launch("x", rows=live(3))
    monkeypatch.setenv(GB.ENV_BOARD, remote)
    monkeypatch.setenv(GB.ENV_SESSION, "alpha")
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "mine"))
    monkeypatch.setattr("studygate.infra.lambda_session.api", lambda *a, **k: {"data": live(3)})
    from studygate.infra import gpu_transport as GT
    assert GT.live_instance_count() == 4          # 3 live + the other session's launch in flight


def test_unregister_drops_the_boards_instance_entry_and_withdraws_the_offer(monkeypatch, tmp_path, remote, clock):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    monkeypatch.setenv(GB.ENV_BOARD, remote)
    monkeypatch.setenv(GB.ENV_SESSION, "alpha")
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "clone_alpha"))
    reg = str(tmp_path / "reg.json")
    W.register(dict(dir=host.dir, instance_id="inst-1", until=1, since=0), reg)
    assert W.unregister(host.dir, reg)
    b = off.read(include_expired=True)
    assert b["instances"] == [] and b["offers"][0]["state"] == "withdrawn"


def test_launch_slot_claims_on_the_board_and_records_the_instance(monkeypatch, tmp_path, remote, clock):
    from studygate.core import launch
    monkeypatch.setenv(GB.ENV_BOARD, remote)
    monkeypatch.setenv(GB.ENV_SESSION, "alpha")
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "clone"))
    rival = make_board(remote, tmp_path, "beta", time.time)      # the real clock: launch_slot's board uses it too
    reg = str(tmp_path / "res.json")
    state = tmp_path / "run1" / "session"
    os.makedirs(state)
    with launch.launch_slot(str(state), 6, read=lambda: live(4), path=reg) as ok:
        assert ok
        assert len(rival.read()["claims"]) == 1
        json.dump(dict(instance_id="new-1", type="gpu_1x_h100_pcie", deadline_unix=clock.t + 99999, launch_reserved=True,
                       hourly_usd=3.0), open(state / "receipt.json", "w"))
    b = rival.read()
    assert b["claims"] == [] and [i["instance_id"] for i in b["instances"]] == ["new-1"]
    # a second launch while the other session has one in flight: the 6th is still free, the 7th is refused
    rival.claim_launch("x", rows=live(4))
    state2 = tmp_path / "run2" / "session"
    os.makedirs(state2)
    with launch.launch_slot(str(state2), 6, read=lambda: live(5), path=str(tmp_path / "res2.json")) as ok:
        assert not ok                                # 5 live + the rival's claim = 6


def test_status_cli_prints_the_board(monkeypatch, tmp_path, remote, clock, capsys):
    off, tak, host, w, ad, offer = setup_offer(remote, tmp_path, clock)
    monkeypatch.setenv(GB.ENV_BOARD, remote)
    monkeypatch.setenv(GB.ENV_SESSION, "gamma")
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "clone_ws"))
    GB.main(["status", "--no-lambda"])
    out = capsys.readouterr().out
    assert "offer " + offer["offer_id"] in out and "instance inst-1" in out and "Qwen/Qwen3-4B" in out
    with pytest.raises(SystemExit):
        GB.main(["--no-board", "status"])


def test_smoke_two_sessions_race_for_the_sixth_slot_and_hand_over_a_host(tmp_path, monkeypatch, capsys):
    """Separate processes and work dirs, one bare board remote, one mocked Lambda; emulated host (stub model)."""
    from studygate.infra import smoke_gpu_board
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    saved = dict(os.environ)   # the smoke applies the run rules to this process; give the next test its environment back
    try:
        rep = smoke_gpu_board.main(["--work", str(tmp_path / "work")])
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert "SMOKE OK" in capsys.readouterr().out
    assert sorted(r["won"] for r in rep["race"].values()) == [False, True]
    assert rep["offerer"]["offer_state"] == "handed_off" and rep["mismatch"]["refused"]
    assert rep["taker"]["slot_numbers"] == [2]


def test_no_board_flags_exist_and_turn_the_board_off(monkeypatch):
    from studygate.exp import cli
    monkeypatch.setenv(GB.ENV_BOARD, "somewhere")
    src = open(cli.__file__).read()
    assert '"--no-board"' in src and 'os.environ["STUDYGATE_GPU_BOARD"] = "off"' in src
    assert '"--no-board"' in open(os.path.join(os.path.dirname(cli.__file__), "..", "core", "launch.py")).read()


# ================================================================================================ automatic sharing
import sys  # noqa: E402
import types  # noqa: E402


@pytest.fixture
def real_files(tmp_path, monkeypatch):
    """Host files for the fingerprint: the real hashing and the real pins of the config (STUDYGATE_TEST)."""
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    d = tmp_path / "files"
    d.mkdir()
    out = []
    for n in ("nm_shared.py", "runner.py", "nm_study_a.py"):
        (d / n).write_text(f"# {n}\n")
        out.append(str(d / n))
    return out


_CLOCKS = []


def offer_for(remote, tmp_path, clock, files, *, host_files=None, gpu_type="gpu_1x_h100_pcie", warm_s=900):
    """An offer from session ``alpha`` whose host was started from ``host_files`` (default: ``files``)."""
    _CLOCKS.append(clock)
    manifest, pins = H.local_identity(None, host_files or files)
    off = make_board(remote, tmp_path, "alpha", clock)
    host = tiny_host(tmp_path, "host_a", clock=clock, manifest=manifest)
    st = host.state()
    st["pins"] = pins
    host.put(st)
    w = Watchers()
    ad = FakeAdapter(w, lambda: off)
    sdir = json.load(open(os.path.join(host.info()["dir"], "receipt.json")))
    sdir["type"] = gpu_type
    json.dump(sdir, open(os.path.join(host.info()["dir"], "receipt.json"), "w"))
    offer = H.offer_host(off, host.dir, step="study-a", warm_until=clock() + warm_s, adapter=ad, now=clock, host=host)
    return off, host, w, ad, offer


def serving_tick(off, host, ad, clock=None, advance=1.0):
    def tick():
        c = clock or _CLOCKS[-1]
        c.t += advance
        H.serve_once(off, host.dir, adapter=ad, release=lambda *a: None, now=c, host=host,
                     registry=str(host.dir) + "_reg.json")
    return tick


def auto(tak, tmp_path, files, w, tick, clock, **kw):
    args = dict(files=files, cfg=None, step="WS3", reserved_usd=5.0, max_minutes=60, batch_minutes=15, workdir=str(tmp_path / "taker"),
                adapter=FakeAdapter(w), now=clock, sleep=lambda s: None, tick=tick, registry=str(tmp_path / "taker_reg.json"),
                log=lambda *a: None)
    args.update(kw)
    return H.auto_take(tak, **args)


# -- the watcher
def _sleeper(cmd, env, log_path):
    return subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(1)", "gpu_board"], start_new_session=True)


def test_auto_offer_starts_one_watcher_records_its_pid_and_release_stops_it(tmp_path, monkeypatch):
    d = tmp_path / "hostdir"
    d.mkdir()
    rec = H.start_watcher(str(d), time.time() + 600, spawn=_sleeper)
    try:
        wait_end = time.time() + 10          # under load the child may not have exec'd yet: its command line is still the parent's
        while "gpu_board" not in H._cmdline(rec["pid"]) and time.time() < wait_end:
            time.sleep(0.05)
        assert json.load(open(d / H.WATCHER_FILE))["pid"] == rec["pid"] and H.helper_up(rec["pid"])
        assert H.start_watcher(str(d), time.time() + 600, spawn=pytest.fail)["pid"] == rec["pid"]   # one per host dir
        reg = str(tmp_path / "reg.json")
        W.register(dict(dir=str(d), instance_id="inst-1", until=1, since=0), reg)
        monkeypatch.delenv(GB.ENV_BOARD, raising=False)          # stopping the watcher needs no board
        assert W.unregister(str(d), reg)
        deadline = time.time() + 5
        while H.helper_up(rec["pid"]) and time.time() < deadline:
            time.sleep(0.05)
        assert not H.helper_up(rec["pid"]) and not (d / H.WATCHER_FILE).exists()
    finally:
        H.kill_pid(rec["pid"], expect="gpu_board")


def test_a_watcher_never_stops_itself_and_leaves_an_unrelated_pid_alone(tmp_path):
    d = tmp_path / "h"
    d.mkdir()
    cio_json = lambda o: json.dump(o, open(d / H.WATCHER_FILE, "w"))   # noqa: E731
    cio_json(dict(pid=os.getpid()))
    assert H.stop_watcher(str(d)) is False and (d / H.WATCHER_FILE).exists()
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        cio_json(dict(pid=p.pid))                                 # a reused PID that is not a gpu_board process
        H.stop_watcher(str(d))
        assert H.helper_up(p.pid)
    finally:
        p.kill()
        p.wait()


def test_warm_host_leave_posts_the_offer_and_starts_the_watcher_only_with_the_board(monkeypatch, tmp_path, remote, clock):
    from studygate.exp import compute as CP
    calls = []
    monkeypatch.setattr(H, "offer_host", lambda board, d, **kw: calls.append(("offer", d)) or dict(offer_id="o1"))
    monkeypatch.setattr(H, "start_watcher", lambda d, until, **kw: calls.append(("watch", d)) or dict(pid=1))
    me = types.SimpleNamespace(dir=str(tmp_path / "h"), registry=None, log=lambda *a: None)
    doc = dict(until=time.time() + 900)
    monkeypatch.setenv(GB.ENV_BOARD, "off")
    CP.WarmHost._post_board_offer(me, doc, str(tmp_path / "raw"))
    assert calls == []                                                          # board off: nothing happens
    monkeypatch.setenv(GB.ENV_BOARD, remote)
    monkeypatch.setenv(GB.ENV_SESSION, "alpha")
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "clone"))
    CP.WarmHost._post_board_offer(me, doc, str(tmp_path / "raw"))
    assert calls == [("offer", me.dir), ("watch", me.dir)]


# -- the automatic take
def test_auto_take_picks_a_matching_offer_and_reports_which_path(remote, tmp_path, clock, real_files):
    off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files)
    tak = make_board(remote, tmp_path, "beta", clock)
    logs = []
    got = auto(tak, tmp_path, real_files, w, serving_tick(off, host, ad), clock, allowed_types=["gpu_1x_h100_pcie"], log=logs.append)
    assert got, logs
    assert got["path"] == f"took offer {offer['offer_id']}" and got["instance_id"] == "inst-1"
    st = SH.SharedHost(got["dir"]).state()
    assert st["taken_from"] == offer["offer_id"] and host.state()["status"] == "handed_off"


def test_auto_take_caps_the_taker_at_its_own_max_minutes_from_the_handover(remote, tmp_path, clock, real_files):
    off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files)
    seen = {}

    class Spy(FakeAdapter):
        def attach(self, offer, host, *, reserved_usd, handoff_unix, deadline_unix=None):
            seen.update(deadline=deadline_unix, H=handoff_unix, reserved=reserved_usd)
            return super().attach(offer, host, reserved_usd=reserved_usd, handoff_unix=handoff_unix)

    tak = make_board(remote, tmp_path, "beta", clock)
    got = auto(tak, tmp_path, real_files, w, serving_tick(off, host, ad), clock, adapter=Spy(w), max_minutes=45, reserved_usd=3.0)
    assert got and seen["deadline"] == seen["H"] + 45 * 60 < offer["deadline_unix"] and seen["reserved"] == 3.0


@pytest.mark.parametrize("what", ["other_code", "too_short", "type", "own_session"])
def test_auto_take_skips_a_mismatched_or_unfit_offer_and_launches(remote, tmp_path, clock, real_files, what):
    kw, files = {}, real_files
    if what == "other_code":
        other = tmp_path / "other"
        other.mkdir()
        (other / "nm_shared.py").write_text("# different core file\n")
        (other / "runner.py").write_text("# runner.py\n")
        hf = [str(other / "nm_shared.py"), str(other / "runner.py")]
        off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files, host_files=hf)
    elif what == "too_short":
        off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files, warm_s=H.MIN_TAKE_S + 60)
        kw["batch_minutes"] = 15          # 15 min batch > 4 min of warm window
    elif what == "type":
        off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files, gpu_type="gpu_1x_a10")
        kw["allowed_types"] = ["gpu_1x_h100_pcie"]
    else:
        off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files)
        tak = off
    tak = off if what == "own_session" else make_board(remote, tmp_path, "beta", clock)
    logs = []
    assert auto(tak, tmp_path, real_files, w, serving_tick(off, host, ad), clock, log=logs.append, **kw) is None
    assert tak.read(include_expired=True)["takes"] == [] and host.state()["status"] == "open" and w.offerer and not w.taker
    if what != "own_session":
        assert any("skip offer" in str(m) for m in logs)


def test_a_take_that_times_out_withdraws_and_falls_back_to_a_launch(remote, tmp_path, clock, real_files):
    off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files)
    tak = make_board(remote, tmp_path, "beta", clock)
    logs = []

    def silent_offerer():          # nobody runs `serve`: the grant never comes; 60 s pass per poll
        clock.t += 60

    got = auto(tak, tmp_path, real_files, w, silent_offerer, clock, bound_s=180, log=logs.append)
    assert got is None
    ts = tak.read(include_expired=True)["takes"]
    assert [k["state"] for k in ts] == ["withdrawn"] and "no grant" in ts[0]["why"]
    assert off.offers()[0]["state"] == "offered" and w.offerer          # the offer stays open, the host stays watched
    assert any("not taken" in str(m) for m in logs)


def test_two_takers_race_for_one_offer_exactly_one_wins_the_other_launches(remote, tmp_path, real_files, monkeypatch):
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    off, host, w, ad, offer = offer_for(remote, tmp_path, time.time, real_files, warm_s=2400)
    stop, out, logs = threading.Event(), {}, []

    def serve():
        while not stop.is_set():
            H.serve_once(off, host.dir, adapter=ad, release=lambda *a: None, now=time.time, host=host,
                         registry=str(tmp_path / "reg_off.json"))
            time.sleep(0.05)

    def taker(slug):
        b = GB.Board(remote, slug, str(tmp_path / f"c_{slug}"), sleep=lambda s: None)
        out[slug] = H.auto_take(b, files=real_files, cfg=None, step=slug, reserved_usd=5.0, max_minutes=60, batch_minutes=15,
                                workdir=str(tmp_path / slug), adapter=FakeAdapter(w), sleep=time.sleep, tick=lambda: time.sleep(0.05),
                                registry=str(tmp_path / f"reg_{slug}.json"), bound_s=60, log=lambda *a, s=slug: logs.append((s, a)))

    th = threading.Thread(target=serve)
    th.start()
    ts = [threading.Thread(target=taker, args=(s,)) for s in ("beta", "gamma")]
    [t.start() for t in ts]
    [t.join(90) for t in ts]
    stop.set()
    th.join(10)
    won = [s for s, v in out.items() if v]
    assert len(won) == 1 and len([s for s, v in out.items() if v is None]) == 1, (out, logs)
    assert off.read(include_expired=True)["offers"][0]["granted_to"] == won[0]


# -- the pool's launch path
def test_pool_logs_launched_when_the_board_offers_nothing_and_took_offer_when_it_does(tmp_path):
    from tests.test_gpu_pool import Rig as PoolRig     # the pool's own emulated rig
    seen = []
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    rig = PoolRig(tmp_path / "a", [0], n=6, minutes=1.0, shared_take=lambda wid: seen.append(wid))
    rig.run()
    rec = json.load(open(os.path.join(rig.work, "workers", "w01", "worker.json")))
    rcpt = json.load(open(os.path.join(rig.work, "receipts", "w01.json")))
    assert seen == ["w01"] and rec["launch_path"] == "launched" and rcpt["launch_path"] == "launched"

    rig2 = PoolRig(tmp_path / "b", [0], n=6, minutes=1.0)

    def take(wid):
        be = rig2.factory(wid)
        be.launch_path = "took offer o123"
        return be

    rig2.pool.shared_take = take
    rig2.run()
    rec2 = json.load(open(os.path.join(rig2.work, "workers", "w01", "worker.json")))
    assert rec2["launch_path"] == "took offer o123"
    assert json.load(open(os.path.join(rig2.work, "receipts", "w01.json")))["launch_path"] == "took offer o123"


def test_a_shared_take_that_raises_launches_as_today(tmp_path):
    from tests.test_gpu_pool import Rig as PoolRig

    def boom(wid):
        raise RuntimeError("board down")

    rig = PoolRig(tmp_path, [0], n=6, minutes=1.0, shared_take=boom)
    out = rig.run()
    assert out["left"] == 0 and json.load(open(os.path.join(rig.work, "workers", "w01", "worker.json")))["launch_path"] == "launched"


def test_defaults_are_unchanged_with_the_board_off(tmp_path, monkeypatch):
    from tests.test_gpu_pool import Rig as PoolRig
    monkeypatch.setenv(GB.ENV_BOARD, "off")
    from studygate.infra import gpu_pool as GP
    assert GP.make_shared_take(types.SimpleNamespace(work=str(tmp_path)), None, [], 1.0) is None
    rig = PoolRig(tmp_path, [0], n=6, minutes=1.0)
    rig.run()
    rec = json.load(open(os.path.join(rig.work, "workers", "w01", "worker.json")))
    assert rec["launch_path"] is None and "launch_path" not in json.load(open(os.path.join(rig.work, "receipts", "w01.json")))
    from studygate.exp import cli
    monkeypatch.setattr(GB, "board_or_none", lambda *a, **k: pytest.fail("the board was touched"))
    assert cli._board_take(types.SimpleNamespace(), types.SimpleNamespace(backend="lambda"), print) is None


def test_no_shared_take_flag_opts_out_of_the_pool_and_exp_paths(monkeypatch, tmp_path, remote):
    monkeypatch.setenv(GB.ENV_BOARD, remote)
    monkeypatch.setenv(GB.ENV_SESSION, "alpha")
    monkeypatch.setenv(GB.ENV_DIR, str(tmp_path / "clone"))
    from studygate.exp import cli
    monkeypatch.setattr(GB, "board_or_none", lambda *a, **k: pytest.fail("the board was touched"))
    assert cli._board_take(types.SimpleNamespace(), types.SimpleNamespace(backend="lambda", no_shared_take=True), print) is None
    assert "--no-shared-take" in open(cli.__file__).read() and "--no-shared-take" in open(GP_FILE).read()


GP_FILE = os.path.join(os.path.dirname(H.__file__), "gpu_pool.py")


# -- wide matching (the default)
def other_files(tmp_path, changed=("nm_study_a.py",)):
    """A second checkout's host files: the same core files, another copy of ``changed``."""
    d = tmp_path / "other_files"
    d.mkdir(exist_ok=True)
    out = []
    for n in ("nm_shared.py", "runner.py", "nm_study_a.py"):
        (d / n).write_text(f"# {n}\n" + ("# other copy\n" if n in changed else ""))
        out.append(str(d / n))
    return out


def test_wide_check_blocks_only_pins_and_core_files_and_lists_files_to_ship(remote, tmp_path, clock, real_files):
    off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files[:2])          # the host lacks nm_study_a.py
    manifest, pins = H.local_identity(None, real_files)
    assert H.mismatch_reasons(offer, manifest, pins)                                     # exact fingerprint: no match
    assert H.wide_check(offer, manifest, pins) == ([], ["nm_study_a.py"])
    key = next(iter(offer["pins"]))
    assert key in H.wide_check(offer, manifest, dict(pins, **{key: "9.9-other"}))[0][0]
    assert "core host file differs" in H.wide_check(offer, dict(manifest, **{"nm_shared.py": "0" * 64}), pins)[0][0]
    assert H.wide_check(offer, dict(manifest, **{"runner.py": "1" * 64}), pins)[0]
    # the host holds another copy of a non-core file: no longer a reason, the taker's copy is shipped to replace it
    offer2 = dict(offer, manifest=dict(offer["manifest"], **{"nm_study_a.py": "3" * 64}))
    assert H.wide_check(offer2, manifest, pins) == ([], ["nm_study_a.py"])
    assert H.wide_check(offer, *H.local_identity(None, real_files[:2])) == ([], [])      # identical: nothing to ship


def test_a_wide_take_is_the_default_and_ships_changed_and_new_files(remote, tmp_path, clock, real_files, monkeypatch):
    host_files = other_files(tmp_path)                                                    # the host has another nm_study_a.py
    off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files, host_files=host_files)
    assert H.mismatch_reasons(offer, *H.local_identity(None, real_files))
    tak = make_board(remote, tmp_path, "gamma", clock)
    ups, logs = [], []
    monkeypatch.setattr(H, "ship_code", lambda host, files, names: ups.append(list(names)))
    assert auto(tak, tmp_path, real_files, w, serving_tick(off, host, ad), clock, wide=False, log=logs.append) is None  # opt-out
    out = H.auto_take(tak, files=real_files, cfg=None, step="x", reserved_usd=5, max_minutes=60, batch_minutes=15,
                      workdir=str(tmp_path / "w2"), adapter=FakeAdapter(w), now=clock, sleep=lambda s: None,
                      tick=serving_tick(off, host, ad), registry=str(tmp_path / "r2.json"), log=logs.append)   # no wide= given
    assert out and out["path"].startswith("took offer"), logs
    claim = [k for k in tak.read(include_expired=True)["takes"] if k["session"] == "gamma"][0]
    assert claim["compat"] == "wide" and claim["state"] == "attached" and ups == [["nm_study_a.py"]]


def test_an_identical_host_is_taken_exactly_and_ships_nothing(remote, tmp_path, clock, real_files, monkeypatch):
    off, host, w, ad, offer = offer_for(remote, tmp_path, clock, real_files)
    tak = make_board(remote, tmp_path, "gamma", clock)
    monkeypatch.setattr(H, "ship_code", lambda *a, **k: pytest.fail("an exact match ships nothing"))
    out = auto(tak, tmp_path, real_files, w, serving_tick(off, host, ad), clock)
    assert out and [k for k in tak.read(include_expired=True)["takes"]][0]["compat"] == "exact"


class FakeJob:
    """The host's job dir: one dict of name -> bytes behind ``transport()`` and ``handshake()``."""

    def __init__(self, files):
        self.files, self.corrupt = dict(files), set()

    def jlist(self):
        return sorted(self.files)

    def jget(self, name, binary=False):
        data = self.files[name]
        return b"stale" if name in self.corrupt else data

    def jput(self, name, data):
        self.files[name] = bytes(data) if isinstance(data, (bytes, bytearray)) else data.encode()

    def put_new(self, name, data):
        assert name not in self.files, f"{name} exists: put_new must never replace"
        self.files[name] = bytes(data) if isinstance(data, (bytes, bytearray)) else data.encode()


def test_ship_code_replaces_changed_files_adds_new_ones_and_verifies_by_reading_back(tmp_path, real_files, monkeypatch):
    from studygate.host import nm_orders
    host = tiny_host(tmp_path, "ship", clock=Clock())
    job = FakeJob({"nm_study_a.py": b"# the offerer's old copy\n", "nm_old_only.py": b"x"})
    monkeypatch.setattr(SH.SharedHost, "transport", lambda self: job)
    monkeypatch.setattr(SH.SharedHost, "handshake", lambda self: job)
    new_b = tmp_path / "files" / "nm_study_b.py"
    new_b.write_text("# b\n")
    sent = H.ship_code(host, real_files + [str(new_b)], ["nm_study_a.py", "nm_study_b.py"])
    assert job.files["nm_study_a.py"] == b"# nm_study_a.py\n" and job.files["nm_study_b.py"] == b"# b\n"   # replaced, added
    assert job.files["nm_old_only.py"] == b"x"                                                          # others untouched
    st = host.state()
    assert st["manifest"]["nm_study_a.py"] == sent["nm_study_a.py"] == nm_orders.sha256_bytes(b"# nm_study_a.py\n")
    assert st["uploaded_files"] == ["nm_study_a.py", "nm_study_b.py"] and st["replaced_files"] == ["nm_study_a.py"]
    with pytest.raises(H.TakeRefused, match="core host file"):
        H.ship_code(host, real_files, ["nm_shared.py"])
    job.corrupt.add("nm_study_a.py")                       # the host answers with other bytes after the upload
    with pytest.raises(H.TakeRefused, match="another copy"):
        H.ship_code(host, real_files, ["nm_study_a.py"])


def test_the_host_imports_a_replaced_file_fresh_for_the_next_slot(tmp_path, monkeypatch):
    """The host side of a wide take: a handler file replaced in the job dir is what the next slot imports."""
    from studygate.host import nm_shared
    d = tmp_path / "job"
    d.mkdir()
    monkeypatch.syspath_prepend(str(d))
    (d / "nm_stale_probe.py").write_text("VALUE = 'offerer copy'\n")
    import importlib
    first = importlib.import_module("nm_stale_probe")
    assert first.VALUE == "offerer copy"
    (d / "nm_stale_probe.py").write_text("VALUE = 'taker copy, longer so the size differs'\n")   # what ship_code does
    nm_shared.fresh_modules(str(d))
    try:
        assert importlib.import_module("nm_stale_probe").VALUE.startswith("taker copy")
    finally:
        sys.modules.pop("nm_stale_probe", None)


def test_every_module_the_host_keeps_between_slots_is_a_core_file_so_it_can_never_be_swapped_stale():
    from studygate.host import nm_shared
    kept = {n + ".py" for n in nm_shared.KEEP_MODULES}
    assert kept - set(H.CORE_FILES) <= {"job_util.py"}, "a module kept across slots must be in gpu_handoff.CORE_FILES"
    assert "job_util.py" not in {os.path.basename(f) for f in SH.host_job_files()}     # not shipped, so never differs
