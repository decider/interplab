"""The shared direct caller (interplab/common/llm.py): costs, requests, cache hits and retries, on mock
clients only (no network, no spend).

Golden values were recorded once, before the callers shared one implementation: ``fixtures/common_llm_golden.json``
(costs from usage, the flat-rate bill, the cache-priced client, the retry schedule)."""
import json
import os
from types import SimpleNamespace

import pytest

from interplab.common import llm as CL

GRID = [(0, 0), (1, 1), (1234, 567), (99_999, 10), (100_000, 10), (100_001, 10), (250_000, 4000)]


# ------------------------------------------------------------------------------- golden values

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
GOLDEN = json.load(open(os.path.join(FIXTURES, "common_llm_golden.json")))
FLAT_PRICES = {m: tuple(v) for m, v in GOLDEN["prices"].items()}
GRID = [(0, 0), (1, 1), (1234, 567), (99_999, 10), (100_000, 10), (100_001, 10), (250_000, 4000)]


def golden_flat_cost(model, tin, tout):
    return next(r[3] for r in GOLDEN["flat_cost"] if r[:3] == [model, tin, tout])


# ----------------------------------------------------------------------------------------------------- costs

def test_one_price_table():
    assert CL.FLAT_PRICES == FLAT_PRICES               # the normal rate without the long-prompt rate; Caller bills by it
    assert set(CL.PRICES) == {CL.HAIKU, CL.SONNET}


def test_golden_grids_cover_both_models_and_the_long_prompt_boundary():
    assert {r[0] for r in GOLDEN["cost"]} == {CL.HAIKU, CL.SONNET}
    assert {(r[1], r[2]) for r in GOLDEN["cost"]} == set(GRID)
    assert len(GOLDEN["cost_with_cache"]) == 2 * len(GRID) * 4


@pytest.mark.parametrize("row", GOLDEN["cost"], ids=str)
def test_cost_usd_is_unchanged(row):
    model, tin, tout, usd = row
    assert CL.cost_usd(model, tin, tout) == usd


@pytest.mark.parametrize("row", GOLDEN["cost_with_cache"], ids=str)
def test_cost_usd_with_cache_tokens_is_unchanged(row):
    model, tin, tout, cr, cw, usd = row
    assert CL.cost_usd(model, tin, tout, cr, cw) == usd


def test_unknown_model_raises_keyerror():
    with pytest.raises(KeyError, match="no price for model"):
        CL.price_for("claude-unknown", 10)


@pytest.mark.parametrize("row", GOLDEN["flat_cost"], ids=str)
def test_message_cost_is_unchanged(row):
    model, tin, tout, usd = row
    assert CL.message_cost(model, CL.make_message("{}", tokens_in=tin, tokens_out=tout), prices=FLAT_PRICES) == usd


@pytest.mark.parametrize("row", GOLDEN["flat_cost"], ids=str)
def test_caller_bills_at_the_flat_rate(tmp_path, row):
    """The caller's bill is the flat table (no long-prompt rate)."""
    model, tin, tout, usd = row
    assert CL.Caller(str(tmp_path / "l.jsonl"), cap_usd=1).cost(model, tin, tout) == usd


@pytest.mark.parametrize("row", GOLDEN["cache_priced"], ids=str)
def test_cache_priced_client_is_unchanged(row):
    c = CL.CachePricedClient(CL.MockClient(cache_read=row["cache_read"], cache_write=row["cache_write"]))
    m = c.messages.create(model="m", max_tokens=1)
    assert m.usage.input_tokens == row["input_tokens"] and c.usage_log == row["usage_log"]


# ------------------------------------------------------------------------------ Caller: requests, log, cache

SCHEMA = {"type": "object", "properties": {"variations": {"type": "array"}}}


def _calls():
    return [dict(model=CL.HAIKU, system=f"s{i}", user=f"u{i}", schema=SCHEMA, max_tokens=300, tag=f"t{i % 2}")
            for i in range(5)]


def _rows(path):
    """Log lines without their time fields (``at``, ``t0``, ``latency_s``), which change on every run."""
    return [{k: v for k, v in json.loads(line).items() if k not in ("at", "t0", "latency_s")} for line in open(path)]


def test_caller_sends_and_logs_each_request(tmp_path):
    cl = CL.MockClient(reply={"variations": []}, usage=(100, 50))
    c = CL.Caller(str(tmp_path / "new.jsonl"), cap_usd=5, pool=1, client=cl)
    out = [c.ask(**x) for x in _calls()]
    assert all(o["data"] == {"variations": []} for o in out)
    assert [r["messages"] for r in cl.calls] == [[{"role": "user", "content": f"u{i}"}] for i in range(5)]
    assert [r["system"] for r in cl.calls] == [f"s{i}" for i in range(5)] and {r["max_tokens"] for r in cl.calls} == {300}
    assert all(r["extra_body"]["output_config"]["format"]["schema"] == SCHEMA for r in cl.calls)
    rows = _rows(tmp_path / "new.jsonl")
    assert [r["tag"] for r in rows] == ["t0", "t1", "t0", "t1", "t0"]
    assert all(r["cost_usd"] == 3.5e-05 and r["tokens_in"] == 100 and r["tokens_out"] == 50 and r["ok"] for r in rows)
    assert (c.spent, c.n_calls) == (pytest.approx(5 * 3.5e-05), 5)


def test_shared_caller_resumes_spend_from_the_log_and_stops_at_the_cap(tmp_path):
    log = str(tmp_path / "log.jsonl")
    c = CL.Caller(log, cap_usd=1e-4, pool=1, client=CL.MockClient(usage=(100, 50)))
    c.ask(CL.HAIKU, "s", "u", SCHEMA)
    again = CL.Caller(log, cap_usd=1e-4, client=CL.MockClient())
    assert again.spent == pytest.approx(c.spent) and again.n_calls == 1
    c.ask(CL.HAIKU, "s", "u2", SCHEMA)   # 2 calls x 3.5e-5 USD: still under the cap
    with pytest.raises(CL.OverCap):
        c.ask(CL.HAIKU, "s", "u3", SCHEMA)
        c.ask(CL.HAIKU, "s", "u4", SCHEMA)


def test_a_torn_last_line_in_the_reply_cache_or_log_does_not_stop_a_restart(tmp_path):
    from interplab.common.io import read_jsonl
    log, cache = str(tmp_path / "log.jsonl"), str(tmp_path / "replies.jsonl")
    c = CL.Caller(log, cap_usd=1.0, pool=1, client=CL.MockClient(), cache_path=cache)
    c.ask(CL.HAIKU, "s", "u", SCHEMA)
    for p in (log, cache):   # a kill or a full disk cut the last write
        with open(p, "a") as f:
            f.write('{"key": "half')
    again = CL.Caller(log, cap_usd=1.0, client=CL.MockClient(), cache_path=cache)
    assert again.n_calls == 1 and len(again.cache) == 1
    again.ask(CL.HAIKU, "s", "u2", SCHEMA)   # appends start on a line of their own
    warned = []
    assert len(read_jsonl(cache, warn=warned.append)) == 2 and not warned
    assert '"key": "half' in open(cache + ".torn").read()


def test_read_jsonl_still_raises_on_damage_before_the_last_line(tmp_path):
    from interplab.common.io import read_jsonl
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\nnot json\n{"b": 2}\n')
    with pytest.raises(ValueError, match="line 2"):
        read_jsonl(str(p))
    p.write_text('{"a": 1}\n{"b": 2}')   # complete but unterminated: kept, newline added
    assert read_jsonl(str(p)) == [{"a": 1}, {"b": 2}] and p.read_text().endswith("}\n")


def _cache_text(path):
    """A reply cache's text without each line's ``log`` copy (added when the cache line moved before the log line)."""
    out = []
    for line in open(path):
        r = json.loads(line)
        assert "cost_usd" in r.pop("log")
        out.append(json.dumps(r, sort_keys=True) + "\n")
    return "".join(out)


def test_cache_answers_a_repeat_from_disk_and_a_restart_sends_nothing(tmp_path):
    cl = CL.MockClient(reply={"variations": []})
    c = CL.Caller(str(tmp_path / "n.jsonl"), cap_usd=5, pool=2, client=cl, cache_path=str(tmp_path / "n_cache.jsonl"))
    calls = _calls()
    res = [c.ask(**x) for x in calls] + [c.ask(**x) for x in calls]
    assert c.hits == 5 and cl.n == 5 and len(_rows(tmp_path / "n.jsonl")) == 5
    assert [r.get("cached") for r in res] == [None] * 5 + [True] * 5
    assert _cache_text(tmp_path / "n_cache.jsonl").count("\n") == 5
    keys = [CL.Caller.key(x["model"], x["system"], x["user"], x["schema"], x["max_tokens"], x["tag"], "low") for x in calls]
    assert len(set(keys)) == 5 and keys == [CL.Caller.key(x["model"], x["system"], x["user"], x["schema"],
                                                          x["max_tokens"], x["tag"], "low") for x in calls]
    cold = CL.MockClient(reply={"variations": ["new"]})
    restarted = CL.Caller(str(tmp_path / "r.jsonl"), cap_usd=5, client=cold, cache_path=str(tmp_path / "n_cache.jsonl"))
    assert [restarted.ask(**x)["data"] for x in calls] == [r["data"] for r in res[:5]]
    assert cold.n == 0 and restarted.hits == 5


def test_ask_many_keeps_order_and_returns_errors(tmp_path):
    def reply(params, n):
        if params["messages"][0]["content"] == "bad":
            raise CL.MockAPIError("nope", status_code=400)
        return {"u": params["messages"][0]["content"]}
    c = CL.Caller(str(tmp_path / "l.jsonl"), cap_usd=5, pool=4, client=CL.MockClient(reply=reply), sleep=lambda s: None)
    out = c.ask_many([dict(model=CL.HAIKU, system="s", user=u, schema=SCHEMA) for u in ["a", "bad", "c"]])
    assert out[0]["data"] == {"u": "a"} and "error" in out[1] and out[2]["data"] == {"u": "c"}


# ---------------------------------------------------------------------------------------------------- retries

@pytest.mark.parametrize("g", GOLDEN["retries"], ids=lambda g: f"{g['fail']}x{g['status']}")
def test_caller_retry_schedule(tmp_path, g):
    waits = []
    client = CL.MockClient(reply={"ok": 1}, fail_first=g["fail"], fail_status=g["status"])
    c = CL.Caller(str(tmp_path / "l.jsonl"), cap_usd=5, client=client, sleep=waits.append)
    try:
        r = dict(data=c.ask(CL.HAIKU, "s", "u", SCHEMA)["data"])
    except Exception as e:   # noqa: BLE001
        # RetriesExhausted is a RuntimeError; its message names the number of tries
        name = "RuntimeError" if isinstance(e, CL.RetriesExhausted) else type(e).__name__
        r = dict(error=name, message=str(e))
    assert (r, waits, client.n) == (g["result"], g["waits"], g["n"])


def test_a_reply_cut_at_max_tokens_is_asked_again_once_with_grow_to(tmp_path):
    """A cut-off reply (unparseable, stop max_tokens) is asked again once at ``grow_to``; both calls are logged and billed."""
    def reply(params, n):
        if params["max_tokens"] == 300:
            return CL.make_message('{"a": ', "max_tokens", tokens_in=100, tokens_out=300)
        return CL.make_message('{"a": 1}', "end_turn", tokens_in=100, tokens_out=50)
    cl = CL.MockClient(reply=reply)
    c = CL.Caller(str(tmp_path / "l.jsonl"), cap_usd=5, pool=1, client=cl)
    r = c.ask(CL.HAIKU, "s", "u", SCHEMA, max_tokens=300, grow_to=600, tag="t0")
    assert r["data"] == {"a": 1} and [x["max_tokens"] for x in cl.calls] == [300, 600]
    rows = _rows(tmp_path / "l.jsonl")
    assert [(x["max_tokens"], x["ok"], x["stop"]) for x in rows] == [(300, False, "max_tokens"), (600, True, "end_turn")]
    assert c.n_calls == 2 and c.spent == pytest.approx(sum(x["cost_usd"] for x in rows)) and rows[0]["cost_usd"] > 0
    once = CL.MockClient(reply=reply)           # no grow_to: the cut-off reply stands, one call
    r1 = CL.Caller(str(tmp_path / "m.jsonl"), cap_usd=5, pool=1, client=once).ask(CL.HAIKU, "s", "u", SCHEMA, max_tokens=300)
    assert once.n == 1 and r1["data"] is None and r1["stop"] == "max_tokens"
    fine = CL.MockClient(reply={"a": 1})        # a reply that parses is never asked again
    CL.Caller(str(tmp_path / "n.jsonl"), cap_usd=5, pool=1, client=fine).ask(CL.HAIKU, "s", "u", SCHEMA, max_tokens=300,
                                                                              grow_to=600)
    assert fine.n == 1


def test_mock_client_reply_and_failure_shapes():
    """``MockClient(reply, cache_read, cache_write, fail_first)`` fails first, then answers with the usage it was given."""
    f = CL.MockClient(reply='{"a": 1}', cache_read=5, cache_write=6, fail_first=1)
    with pytest.raises(RuntimeError, match="overloaded"):
        f.messages.create(model="m", system="s")
    m = f.messages.create(model="m", system="s")
    assert m.content[0].text == '{"a": 1}' and m.stop_reason == "end_turn" and m.stop_details is None
    assert (m.usage.input_tokens, m.usage.output_tokens, m.usage.cache_read_input_tokens,
            m.usage.cache_creation_input_tokens) == (100, 20, 5, 6)
    assert len(f.calls) == 2


def test_retry_call_policy():
    n = {"k": 0}

    def flaky():
        n["k"] += 1
        if n["k"] < 3:
            raise RuntimeError("x")
        return "ok"
    waits = []
    assert CL.retry_call(flaky, CL.Retry(tries=3, wait=lambda a, e: a), sleep=waits.append) == "ok" and waits == [0, 1]
    with pytest.raises(CL.RetriesExhausted) as ei:
        CL.retry_call(lambda: 1 / 0, CL.Retry(tries=2), sleep=lambda s: None)
    assert isinstance(ei.value.last, ZeroDivisionError) and ei.value.tries == 2


def test_parse_message_and_mock_reply_shapes():
    assert CL.parse_message(CL.make_message('{"a": 1}'))[:2] == ("ok", {"a": 1})
    assert CL.parse_message(CL.make_message("[1]"))[0] == "malformed"
    assert CL.parse_message(CL.make_message("", "refusal", category="c"))[0::4] == ("refused", "c")


# ------------------------------------------------------------------- cache line before log line (kill and resume)

class _KilledBeforeLog(CL.Caller):
    """Dies like a SIGKILL right after a reply landed: the first log write never happens."""
    def _record(self, row, usd):
        raise SystemExit("killed between the cache line and the log line")


def test_cache_line_is_written_before_the_log_line_and_carries_it(tmp_path):
    log, cache = str(tmp_path / "log.jsonl"), str(tmp_path / "cache.jsonl")
    c = CL.Caller(log, cap_usd=5, pool=1, client=CL.MockClient(reply={"a": 1}), cache_path=cache)
    c.ask(CL.HAIKU, "s", "u", SCHEMA, tag="t1")
    (cl,) = [json.loads(x) for x in open(cache)]
    (lg,) = [json.loads(x) for x in open(log)]
    assert cl["log"] == lg and cl["data"] == {"a": 1}


def test_a_kill_between_cache_and_log_repays_nothing_and_logs_once(tmp_path):
    log, cache = str(tmp_path / "log.jsonl"), str(tmp_path / "cache.jsonl")
    first = CL.MockClient(reply={"a": 1}, usage=(100, 50))
    k = _KilledBeforeLog(log, cap_usd=5, pool=1, client=first, cache_path=cache)
    with pytest.raises(SystemExit):
        k.ask(CL.HAIKU, "s", "u", SCHEMA, tag="t1")
    assert first.n == 1 and not os.path.exists(log) and len(open(cache).readlines()) == 1
    cold = CL.MockClient(reply={"a": 2})
    again = CL.Caller(log, cap_usd=5, pool=1, client=cold, cache_path=cache)
    r = again.ask(CL.HAIKU, "s", "u", SCHEMA, tag="t1")
    assert r["data"] == {"a": 1} and r.get("cached") and cold.n == 0          # answered from disk, not repaid
    (lg,) = [json.loads(x) for x in open(log)]                                 # the paid call, logged exactly once
    assert lg["tag"] == "t1" and lg["cost_usd"] > 0
    assert again.spent == pytest.approx(lg["cost_usd"]) and again.n_calls == 1
    third = CL.Caller(log, cap_usd=5, pool=1, client=cold, cache_path=cache)   # a second restart adds nothing
    assert len(open(log).readlines()) == 1 and third.spent == pytest.approx(lg["cost_usd"])


def test_an_ask_uncached_override_is_still_cached(tmp_path):
    class Plain(CL.Caller):
        def ask_uncached(self, model, system, user, schema, max_tokens=2000, tag=None, effort="low", grow_to=None):
            self._record(dict(at=1.0, model=model, tag=tag, cost_usd=0.01, ok=True), 0.01)
            return dict(data={"x": 1}, text='{"x": 1}', cost_usd=0.01, stop="end_turn")
    log, cache = str(tmp_path / "log.jsonl"), str(tmp_path / "cache.jsonl")
    p = Plain(log, cap_usd=5, pool=1, client=CL.MockClient(), cache_path=cache)
    p.ask(CL.HAIKU, "s", "u", SCHEMA, tag="t")
    assert p.ask(CL.HAIKU, "s", "u", SCHEMA, tag="t").get("cached")
    (cl,) = [json.loads(x) for x in open(cache)]
    assert "log" not in cl and len(open(log).readlines()) == 1
