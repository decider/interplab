import json
import os

import pytest

from studygate.common import telemetry as T


@pytest.fixture
def ev(tmp_path, monkeypatch):
    p = tmp_path / "sub" / "events.jsonl"
    monkeypatch.setenv("STUDYGATE_EVENTS", str(p))
    T._STATE.update(dir=None, step="demo", started=set())
    return p


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def test_first_event_is_restart_with_boot_and_pid(ev):
    assert T.emit("heartbeat", phase="p", n_items=3, usd=0.5, usd_kind="api")
    r = rows(ev)
    assert [x["event"] for x in r] == ["restart", "heartbeat"]
    assert r[0]["pid"] == os.getpid() and r[0]["v"] == 1 and r[0]["step"] == "demo"
    assert r[1]["usd"] == 0.5 and r[1]["n_items"] == 3 and r[1]["phase"] == "p"
    assert set(T.FIELDS) | {"boot_id", "pid", "git", "ts", "v"} <= set(r[1])


def test_span_writes_start_end_and_info(ev):
    with T.span("labels", n_items=5) as info:
        info["usd"] = 1.25
    r = rows(ev)
    assert [x["event"] for x in r] == ["restart", "start", "end"]
    assert r[2]["usd"] == 1.25 and r[2]["phase"] == "labels" and r[2]["seconds"] >= 0


def test_wait_span_uses_wait_events(ev):
    with T.span("cap", wait="capacity"):
        pass
    assert [x["event"] for x in rows(ev)][1:] == ["wait_start", "wait_end"]
    assert rows(ev)[-1]["wait"] == "capacity"


def test_span_error_event_and_reraise(ev):
    with pytest.raises(ValueError):
        with T.span("boom"):
            raise ValueError("bad")
    r = rows(ev)
    assert r[-1]["event"] == "error" and "bad" in r[-1]["note"]


def test_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDYGATE_EVENTS", str(tmp_path))   # a directory: open() fails
    T._STATE["started"] = set()
    assert T.emit("start") is False
    with T.span("x") as info:
        info["n_items"] = 1


def test_no_path_no_write(monkeypatch):
    monkeypatch.delenv("STUDYGATE_EVENTS", raising=False)
    T._STATE.update(dir=None, started=set())
    assert T.emit("start") is False


def test_state_dir_default(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDYGATE_EVENTS", raising=False)
    T._STATE.update(dir=None, step=None, started=set())
    T.configure(str(tmp_path / "state"), step="demo2")
    assert T.emit("start", phase="a")
    assert rows(tmp_path / "state" / "events.jsonl")[-1]["step"] == "demo2"
    T._STATE.update(dir=None, step=None, started=set())


def test_wait_capacity_emits(ev, monkeypatch):
    import studygate.infra.lambda_session as ls
    from studygate.core import launch
    monkeypatch.setattr(ls, "api", lambda *a, **k: {"data": {"gpu_x": {"regions_with_capacity_available": ["r"]}}})
    assert launch.wait_capacity(["gpu_x"], 1, 1)
    r = rows(ev)
    assert [x["event"] for x in r][-2:] == ["wait_start", "wait_end"]
    assert r[-1]["wait"] == "capacity" and r[-1]["actor"] == "controller"
