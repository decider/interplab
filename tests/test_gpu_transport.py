"""The shared GPU transport (interplab/infra/gpu_transport.py) on emulated hosts: no GPU, no network, no money.

The host is ``smoke.fake_lambda.FakeOrdersBackend``: a model-free host in a thread behind the Lambda session's shape (a
Jupyter that fails its first calls, early/ and out/ dirs). Covered: launch, re-attach after a restart, a killed host and
the resume, the deadline, idle stop, close, the instance limit; and the exact host actions of one order session
through a restart and a lost host.
"""
import json
import os
import re

import pytest

from interplab.infra import gpu_transport as GT
from interplab.smoke import fake_lambda as FL


class Cfg(dict):
    hash = "cfg-hash-test"


def cfg(**kw):
    c = Cfg({"pool.tick_seconds": 0.02, "job.deadline_margin_minutes": 1, "job.upload_chunk_mb": 16,
             "orders.max_per_file": 2})
    c.update(kw)
    return c


def quiet(*a):
    pass


# ------------------------------------------------------------------------------------------------ recording
class RecTransport:
    """Records every host action that succeeds, except listings (their count depends on timing)."""

    def __init__(self, inner, log):
        self.inner, self.log = inner, log

    def jlist(self):
        return self.inner.jlist()

    def jget(self, name, binary=False):
        out = self.inner.jget(name, binary=binary)
        self.log.append(("jget", name))
        return out

    def jput(self, name, data):
        out = self.inner.jput(name, data)
        self.log.append(("jput", name))
        return out


class RecBackend(FL.FakeOrdersBackend):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.events = []

    def _wrap(self, s):
        s.transport = RecTransport(s.transport, self.events)
        return s

    def open(self, run_id, max_minutes):
        self.events.append(("open", run_id))
        return self._wrap(super().open(run_id, max_minutes))

    def attach(self, st):
        self.events.append(("attach", (st.get("session") or {}).get("run_id")))
        return self._wrap(super().attach(st))

    def close(self, session, timeout=30):
        self.events.append(("close", session.info["run_id"]))
        return super().close(session, timeout=2)


def norm(events, *docs):
    """Replace run ids by R1, R2... in order of appearance; drop times and paths from state docs."""
    ids = {}

    def rid(m):
        return ids.setdefault(m.group(0), f"R{len(ids) + 1}")
    pat = re.compile(r"gpu_phase-\d{8}T\d{6}-[0-9a-f]{4}")
    # a result file may come from early/ (the side fetcher) instead of a jget: a timing race, so result fetches are
    # left out here and the result documents are compared instead
    ev = [tuple(pat.sub(rid, str(x)) for x in e) for e in events if not (e[0] == "jget" and e[1].startswith("nm_k_"))]

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in sorted(o.items())
                    if not (k.endswith("_at") or k in ("at", "seconds", "started", "job", "early", "out", "dir"))}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return pat.sub(rid, o) if isinstance(o, str) else o
    return ev, [clean(d) for d in docs]


# ------------------------------------------------------------------------------------------------ pinned sequence
# The shared transport's host actions for the flow below: open, two orders, a restart (attach: nothing sent again),
# the host killed (attach finds it dead: close, recorded lost), a new host, one order, stop file, close. Any change to
# the action sequence fails here.
ORDER_SESSION_PINNED = [("open", "R1"), ("jput", "orders_0001.jsonl"), ("jget", "nm_index_0001.json"),
                        ("jput", "orders_0002.jsonl"), ("jget", "nm_index_0002.json"), ("attach", "R1"),
                        ("attach", "R1"), ("close", "R1"), ("open", "R2"), ("jput", "orders_0001.jsonl"),
                        ("jget", "nm_index_0001.json"), ("jput", "stop_0001.txt"), ("close", "R2")]


def _order_session_flow(cls, root):
    be = RecBackend(cfg(), [], os.path.join(root, "sessions"))
    work = os.path.join(root, "transport")
    mk = lambda: cls(work, cfg(), be, 30, log=quiet, tick=0.02, poll_s=0.01)   # noqa: E731
    tr = mk()
    tr.open()
    d1, d2 = tr.run("k", {"a": 1}), tr.run("k", {"a": 2})
    tr2 = mk()                                   # a container restart: a new process attaches, sends nothing again
    tr2.open()
    d1b = tr2.run("k", {"a": 1})
    st = json.load(open(os.path.join(work, "session.json")))
    be.HOSTS[st["run_id"]].kill()                # the host is gone (container loss, idle stop)
    tr3 = mk()
    tr3.open()                                   # recorded as lost; a new host
    d3 = tr3.run("k", {"a": 3})
    info = tr3.close()
    docs = [dict(d, served_by="") for d in (d1, d2, d1b, d3)]
    return be.events, json.load(open(os.path.join(work, "session.json"))), docs, info


def test_order_session_action_sequence_is_pinned(tmp_path):
    from interplab.infra import gpu_pool as GP
    ev, *_ = _order_session_flow(GP.OrderSession, str(tmp_path))
    assert norm(ev)[0] == ORDER_SESSION_PINNED


def test_order_session_restart_and_lost_host_send_nothing_twice(tmp_path):
    from interplab.infra import gpu_pool as GP
    ev, st, docs, info = _order_session_flow(GP.OrderSession, str(tmp_path))
    assert [d["args"] for d in docs] == [{"a": 1}, {"a": 2}, {"a": 1}, {"a": 3}]
    kinds = [e[0] for e in ev]
    assert kinds.count("open") == 2 and kinds.count("attach") == 2 and kinds.count("close") == 2
    assert st["status"] == "closed" and len(st["lost"]) == 1 and info["cost_usd"] is not None
    # the restart sent nothing again; the replacement host starts its own numbering, then gets the stop file
    puts = [e[1] for e in ev if e[0] == "jput"]
    assert puts == ["orders_0001.jsonl", "orders_0002.jsonl", "orders_0001.jsonl", "stop_0001.txt"]


# ------------------------------------------------------------------------------------------------ HostSession
def _host(tmp_path, be, **kw):
    return GT.HostSession(str(tmp_path / "st.json"), str(tmp_path / "hs"), be, cfg(), kw.pop("max_minutes", 30),
                          log=quiet, poll_s=0.01, **kw)


def test_launch_is_recorded_before_the_backend_opens(tmp_path):
    seen = {}

    class B(FL.FakeOrdersBackend):
        def open(self, run_id, max_minutes):
            seen.update(json.load(open(tmp_path / "st.json")))
            raise RuntimeError("launch failed after the capacity wait")
    h = _host(tmp_path, B(cfg(), [], str(tmp_path / "s")))
    with pytest.raises(RuntimeError):
        h.open()
    assert seen["status"] == "launching" and seen["info"]["run_id"] == seen["run_id"]


def test_reattach_after_restart_opens_no_new_host(tmp_path):
    be = RecBackend(cfg(), [], str(tmp_path / "s"))
    h = _host(tmp_path, be)
    _, hs = h.open()
    run_id = h.run_id
    h2 = _host(tmp_path, be)
    _, hs2 = h2.open()
    assert h2.run_id == run_id and be.opened == [run_id] and ("attach", run_id) in be.events
    assert h2.close() is not None and h2.state()["status"] == "closed"


def test_killed_host_is_lost_and_a_new_one_opens(tmp_path):
    be = RecBackend(cfg(), [], str(tmp_path / "s"))
    h = _host(tmp_path, be, closed="recover", extra=dict(tag=1))
    h.open()
    first = h.run_id
    be.HOSTS[first].kill()
    h2 = _host(tmp_path, be, closed="recover", extra=dict(tag=1))
    h2.open()
    st = h2.state()
    assert h2.run_id != first and st["lost"][0]["run_id"] == first and st["lost"][0]["receipt"]["cost_usd"] == 0.01
    assert st["tag"] == 1 and len(be.opened) == 2
    h2.close()


def test_deadline_gives_up_and_records_the_session_as_lost(tmp_path):
    be = RecBackend(cfg(), [], str(tmp_path / "s"), unreachable_polls=10 ** 6)
    clock = iter(range(0, 10 ** 7, 600))
    h = _host(tmp_path, be, max_minutes=60, now=lambda: float(next(clock)), sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="never became reachable"):
        h.open()
    st = h.state()
    assert st["status"] == "lost" and st["info"] is None and st["lost"][0]["unreachable"]
    assert [e[0] for e in be.events] == ["open", "close"]       # the instance was closed, not left running


def test_time_left_and_heartbeat(tmp_path):
    h = _host(tmp_path, None, max_minutes=60, now=lambda: 1000.0)
    assert h.time_left() == 3600
    h.put(dict(opened_at=1000.0, run_id="r", status="open"))
    assert h.time_left() == 3600 - 60 and h.heartbeat() == dict(run_id="r", status="open", alive=False,
                                                                 time_left_s=3540.0)


def test_end_kind_tells_idle_stop_deadline_and_loss_apart():
    st = dict(opened_at=1000.0)
    assert GT.end_kind(st, [], 60, now=lambda: 1500.0) == "idle_stop"
    assert GT.end_kind(st, [], 60, now=lambda: 1000.0 + 3600 - 30) == "deadline"
    assert GT.end_kind(st, [("b", {})], 60, now=lambda: 1500.0) == "lost_with_work"


def test_idle_stopped_host_is_replaced_and_settled(tmp_path):
    be = RecBackend(cfg(), [], str(tmp_path / "s"))
    h = _host(tmp_path, be, closed="settle", stages=False)
    h.open()
    first = h.run_id
    h.close()
    h2 = _host(tmp_path, be, closed="settle", stages=False)
    h2.open()
    st = h2.state()
    assert "stages" not in st and st["lost"] == [dict(run_id=first, receipt=st["lost"][0]["receipt"])]
    h2.close()


def test_close_never_raises_when_the_stop_cannot_be_sent(tmp_path):
    class HS:
        def send_stop(self):
            raise RuntimeError("Jupyter not reachable yet")

    class S:
        def alive(self):
            return True

    class B:
        closed = False

        def close(self, session, timeout=3600):
            B.closed = True
    h = _host(tmp_path, B())
    h.put(dict(status="open", run_id="r"))
    assert h.close(S(), HS()) is None and not B.closed and h.state()["status"] == "open"


def test_instance_limit_refuses_a_lambda_launch_before_recording(tmp_path):
    class B(FL.FakeOrdersBackend):
        name = "lambda"
    be = B(cfg(), [], str(tmp_path / "s"))
    h = _host(tmp_path, be, instance_count=lambda: 6, sleep=lambda s: None)
    with pytest.raises(GT.InstanceLimit):
        h.open()
    assert not os.path.exists(tmp_path / "st.json") and be.opened == []

    def broken():
        raise OSError("api down")
    with pytest.raises(GT.InstanceLimit, match="could not count"):
        _host(tmp_path, be, instance_count=broken, sleep=lambda s: None).open()
    h = _host(tmp_path, be, instance_count=lambda: 5)
    h.open()
    assert len(be.opened) == 1
    h.close()


def test_instance_limit_is_checked_for_lambda_backends_by_default(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(GT, "live_instance_count", lambda: calls.append(1) or 6)

    class B(FL.FakeOrdersBackend):
        name = "lambda"
    with pytest.raises(GT.InstanceLimit):
        _host(tmp_path, B(cfg(), [], str(tmp_path / "s")), sleep=lambda s: None).open()
    assert calls
    calls.clear()
    h = _host(tmp_path, FL.FakeOrdersBackend(cfg(), [], str(tmp_path / "s2")))   # emulated: no account call
    h.open()
    assert not calls
    h.close()


def test_fix_stage_is_idempotent_and_numbers_after_known_files(tmp_path):
    class HS:
        def __init__(self):
            self.texts = {}

        def next_orders_number(self, known=()):
            return max(list(known) + [0]) + 1

        def orders_text(self, n, text):
            self.texts[n] = text
    hs, stages = HS(), {"old": [3]}
    nums = GT.fix_stage(hs, stages, "s", [("k", {"i": i}) for i in range(5)], "h", per=2, base=1)
    assert nums == [4, 5, 6] and stages["s"] == nums
    assert GT.fix_stage(hs, stages, "s", [], "h") == nums and len(hs.texts) == 3
    assert GT.fix_stage(HS(), {}, "t", [("k", {})], "h", base=5001) == [5001]


def test_net_retry_retries_then_raises():
    n = []

    def flaky():
        n.append(1)
        if len(n) < 3:
            raise OSError("dropped")
        return "ok"
    assert GT.net_retry(flaky, tries=4, sleep=lambda s: None, log=quiet) == "ok"
    with pytest.raises(OSError):
        GT.net_retry(lambda: (_ for _ in ()).throw(OSError("x")), tries=2, sleep=lambda s: None, log=quiet)


def test_wait_indexes_rides_out_a_connection_reset(capsys):
    """One ECONNRESET from Jupyter while polling must not end the driver: its exit would close the paid host."""
    import urllib.error

    class S:
        def alive(self):
            return True

    class HSt:
        def __init__(self, errs):
            self.indexed, self.errs, self.calls = {}, list(errs), 0

        def poll(self, ed):
            self.calls += 1
            if self.errs:
                raise self.errs.pop(0)
            self.indexed["7"] = {}
    hs = HSt([urllib.error.URLError(ConnectionResetError(104, "reset")), OSError("dropped")])
    GT.wait_indexes(S(), hs, [7], tick=0, sleep=lambda s: None)
    assert hs.calls == 3 and "7" in hs.indexed
    bad = HSt([ValueError("index breaks the handshake")])
    with pytest.raises(ValueError):
        GT.wait_indexes(S(), bad, [7], tick=0, sleep=lambda s: None)
    assert bad.calls == 1


def test_emulated_backend_kinds(tmp_path):
    from interplab.infra import backends
    assert isinstance(GT.emulated_backend(cfg(**{"host.hourly_usd": 1.0}), [], str(tmp_path)), backends.LocalBackend)
    assert isinstance(GT.emulated_backend(cfg(**{"host.hourly_usd": 1.0}), [], str(tmp_path), "fake-lambda"),
                      FL.FakeLambdaBackend)
    with pytest.raises(ValueError):
        GT.emulated_backend(cfg(), [], str(tmp_path), "gpu")


def test_make_backend_builds_each_kind_without_launching(tmp_path):
    from interplab.infra import backends
    from interplab.infra.backends import LambdaWaitBackend
    c = cfg(**{"host.hourly_usd": 1.0})
    files = GT.host_files()
    assert files and all(f.endswith(".py") for f in files)
    lb = GT.make_backend("lambda", c, str(tmp_path / "l"), allow=False, wait_capacity=180, hourly_usd=4.29)
    assert isinstance(lb, LambdaWaitBackend) and lb.wait == 180 and lb.hourly_usd == 4.29 and not lb.inner.allow
    loc = GT.make_backend("local", c, str(tmp_path / "x"), hourly_usd=3.29, python="py")
    assert isinstance(loc, backends.LocalBackend) and loc.hourly_usd == 3.29 and loc.python == "py"
    assert GT.make_backend("local", c, str(tmp_path / "y")).hourly_usd == 1.0
