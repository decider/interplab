"""The one shared caller for direct Anthropic Messages API calls.

Every direct caller in the repo builds on the parts here, so prices, retries, the spend cap and the call log are the
same everywhere:

- :data:`PRICES` and :func:`cost_usd`: one price table (USD per million tokens, list price) and cost from usage, with
  the long-prompt rate and prompt-cache reads (0.1x) and writes (1.25x);
- :class:`Retry` and :func:`retry_call`: retries with backoff; each caller keeps its own policy (tries, waits, which
  errors are worth retrying), so moving to this module changes no caller's behavior;
- :class:`RateGuard`: a sliding 60-second window over requests and tokens;
- :func:`run_pool`: a bounded thread pool, results in order;
- :class:`Caller`: all of it together for JSON-schema calls: bounded pool, spend cap, retries, an optional reply
  cache on disk (a restart repeats no paid call) and a JSONL call log with cost;
- :class:`MockClient` and :func:`make_message`: a deterministic stand-in for ``anthropic.Anthropic`` in tests.

The key is ``STUDYGATE_ANTHROPIC_KEY``, never ``ANTHROPIC_API_KEY``.

    caller = Caller(log_path, cap_usd=2.0, cache_path=cache_path)
    reply = caller.ask(model, system, user, schema, max_tokens=2000)      # -> {"data": {...}, "cost_usd": ...}
    replies = caller.ask_many([dict(model=..., system=..., user=..., schema=...), ...])
"""
import copy
import hashlib
import json
import os
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from studygate.common.io import read_jsonl

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"

# USD per million tokens, list price. Above ``long_above`` input tokens a prompt is billed at the long rate.
PRICES = {
    HAIKU: {"in": 0.10, "out": 0.50, "in_long": 0.50, "out_long": 2.50, "long_above": 100_000},
    SONNET: {"in": 2.00, "out": 10.00},
}
CACHE_READ_FACTOR, CACHE_WRITE_FACTOR = 0.1, 1.25    # prompt-cache prices, times the input price (5-minute cache)


class OverCap(RuntimeError):
    """The caller's spend reached its cap."""


# --------------------------------------------------------------------------------------------------------- prices

def price_pair(model, prices=None):
    """(input, output) USD per million tokens at the normal rate, as the old ``{model: (in, out)}`` tables gave."""
    p = (PRICES if prices is None else prices)[model]
    return (p[0], p[1]) if isinstance(p, (tuple, list)) else (p["in"], p["out"])


# The normal rate only (no long-prompt rate), as ``{model: (in, out)}``: what the judges and the text-generation
# callers have always billed by. ``Caller`` uses it unless given ``prices``.
FLAT_PRICES = {m: price_pair(m) for m in PRICES}


def price_for(model, tokens_in, prices=None):
    """(input, output) USD per million tokens, the long-prompt rate when ``tokens_in`` passes ``long_above``.

    ``prices`` is a table like :data:`PRICES` (a config's ``agents.prices_usd_per_mtok``) or one of ``{model: (in,
    out)}``; the default is :data:`PRICES`. An unknown model raises ``KeyError``."""
    table = PRICES if prices is None else prices
    if model not in table:
        raise KeyError(f"no price for model {model!r} in agents.prices_usd_per_mtok")
    p = table[model]
    if isinstance(p, (tuple, list)):
        return p[0], p[1]
    if "long_above" in p and tokens_in > p["long_above"]:
        return p["in_long"], p["out_long"]
    return p["in"], p["out"]


def cost_usd(model, tokens_in, tokens_out, cache_read=0, cache_write=0, prices=None):
    """USD for one reply from its usage. The long-prompt check counts all input tokens (plain, cache read, cache
    written); cache reads cost 0.1x and cache writes 1.25x the input price."""
    pin, pout = price_for(model, tokens_in + cache_read + cache_write, prices)
    return (tokens_in * pin + tokens_out * pout + cache_read * pin * CACHE_READ_FACTOR +
            cache_write * pin * CACHE_WRITE_FACTOR) / 1e6


def usage_of(m):
    """``dict(tokens_in, tokens_out, cache_read, cache_write)`` from a reply's ``usage`` (missing fields are 0)."""
    u = m.usage
    return dict(tokens_in=int(getattr(u, "input_tokens", 0) or 0), tokens_out=int(getattr(u, "output_tokens", 0) or 0),
                cache_read=int(getattr(u, "cache_read_input_tokens", 0) or 0),
                cache_write=int(getattr(u, "cache_creation_input_tokens", 0) or 0))


def message_cost(model, m, prices=None):
    """USD for one reply, from its usage (cache fields included)."""
    u = usage_of(m)
    return cost_usd(model, u["tokens_in"], u["tokens_out"], u["cache_read"], u["cache_write"], prices=prices)


# ------------------------------------------------------------------------------------------------- replies, requests

def first_text(m):
    """The first text block's text ('' if none)."""
    return next((x.text for x in m.content if getattr(x, "type", "") == "text"), "")


def all_text(m):
    """Every text block's text, joined."""
    return "".join(b.text for b in m.content if getattr(b, "type", "") == "text")


def parse_message(m):
    """(status, data, text, stop_reason, category) from a Messages API response; stop_reason first.

    status is ok | refused | max_tokens | error | malformed; data is the parsed JSON object when ok."""
    text = first_text(m)
    sr = m.stop_reason
    if sr == "refusal":
        det = getattr(m, "stop_details", None)
        cat = getattr(det, "category", None) if det is not None and not isinstance(det, dict) else (det or {}).get("category")
        return "refused", None, text, sr, cat
    if sr == "max_tokens":
        return "max_tokens", None, text, sr, None
    if sr != "end_turn":
        return "error", None, text, sr, None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return "malformed", None, text, sr, None
    return ("ok", data, text, sr, None) if isinstance(data, dict) else ("malformed", None, text, sr, None)


def json_schema_params(model, system, user, schema, max_tokens, effort=None, extra_body=False):
    """Messages API parameters for one single-shot request with a JSON-schema output.

    ``extra_body=True`` puts ``output_config`` under ``extra_body`` (the text-generation callers' wire form)."""
    oc = dict(format=dict(type="json_schema", schema=schema))
    if effort:
        oc["effort"] = effort
    p = dict(model=model, max_tokens=max_tokens, system=system, messages=[dict(role="user", content=user)])
    if extra_body:
        p["extra_body"] = dict(output_config=oc)
    else:
        p["output_config"] = oc
    return p


def with_cached_system(params):
    """The request as sent with prompt caching: the static system prompt as text blocks, the last one marked
    ``cache_control: {"type": "ephemeral"}``. A request without a system prompt is returned unchanged."""
    if not params.get("system"):
        return params
    sys_ = params["system"]
    blocks = [dict(type="text", text=sys_)] if isinstance(sys_, str) else [dict(b) for b in sys_]
    blocks[-1] = dict(blocks[-1], cache_control={"type": "ephemeral"})
    return dict(params, system=blocks)


def request_sha(obj):
    """sha256 of an object's canonical JSON (sorted keys, no spaces)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


DEFAULT_API_BASE = "https://api.anthropic.com"


def api_base():
    """Where study calls go: the provider's own API, unless ``STUDYGATE_ANTHROPIC_BASE_URL`` names another address.
    The base address is always passed to the client, so a variable that a coding agent's own tooling sets for itself
    (``ANTHROPIC_BASE_URL``) never redirects a study's calls, and the study's key is never sent there."""
    return os.environ.get("STUDYGATE_ANTHROPIC_BASE_URL") or DEFAULT_API_BASE


def real_client(timeout=None, max_retries=None):
    """``anthropic.Anthropic`` on ``STUDYGATE_ANTHROPIC_KEY``. Sandbox only: never on a GPU host (no keys on GPU hosts)."""
    import anthropic
    kw = {}
    if timeout is not None:
        kw["timeout"] = timeout
    if max_retries is not None:
        kw["max_retries"] = max_retries
    return anthropic.Anthropic(api_key=os.environ["STUDYGATE_ANTHROPIC_KEY"], base_url=api_base(), **kw)


# ------------------------------------------------------------------------------------------------------- retries

def status_code(e):
    """The HTTP status of an API error, or None (network errors, plain exceptions)."""
    return getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)


def retry_after(e):
    """The ``retry-after`` header of an API error in seconds, or None."""
    h = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        return float(h.get("retry-after")) if h.get("retry-after") is not None else None
    except (TypeError, ValueError):
        return None


class RetriesExhausted(RuntimeError):
    """Every try failed; ``last`` is the last error, ``tries`` how many were made."""

    def __init__(self, last, tries):
        super().__init__(f"API call failed after {tries} tries: {repr(last)[:300]}")
        self.last, self.tries = last, tries


class Retry:
    """A retry policy: ``tries`` attempts; ``wait(attempt, exc)`` seconds after a failed attempt (0-based);
    ``retryable(exc)`` False makes an error final at once; ``sleep_after_last`` also waits after the last failure
    (some callers did). Presets below match each caller's old behavior exactly."""

    def __init__(self, tries=4, wait=None, retryable=None, sleep_after_last=False):
        self.tries = int(tries)
        self.wait = wait or (lambda attempt, e: 2.0 * 2 ** attempt)
        self.retryable = retryable or (lambda e: True)
        self.sleep_after_last = bool(sleep_after_last)


def not_client_error(e):
    """Retry 429 and 5xx and network errors; a 4xx other than 429 is final."""
    code = status_code(e) if getattr(e, "status_code", None) is None else e.status_code
    return not (code is not None and 400 <= code < 500 and code != 429)


def exp_jitter_wait(attempt, e, base=2.0, cap=60.0, rng=random.random):
    """``retry-after`` when the error carries one, else base * 2^attempt (at most ``cap``) with +-25% jitter."""
    w = retry_after(e)
    return w if w is not None else min(cap, base * 2 ** attempt) * (0.75 + 0.5 * rng())


# Text-generation pilot (TG-A Caller): 4 tries, 2, 4, 8, 16 s, a 4xx other than 429 is final.
TEXTGEN_RETRY = dict(tries=4, wait=lambda a, e: 2 ** a * 2, retryable=not_client_error, sleep_after_last=True)
# The judges' ``direct()``: 4 tries, 5, 10, 15 s between, any error retried.
JUDGE_RETRY = dict(tries=4, wait=lambda a, e: 5 * (a + 1))


def retry_call(fn, policy=None, sleep=None, on_retry=None):
    """``fn()`` under ``policy``. A non-retryable error is raised as is; when every try fails, raises
    :class:`RetriesExhausted` carrying the last error. ``on_retry(attempt, exc)`` runs before each wait."""
    policy = policy or Retry()
    sleep = sleep or (lambda s: time.sleep(s))   # looked up at call time, so a test's patched time.sleep applies
    err = None
    for attempt in range(policy.tries):
        try:
            return fn()
        except Exception as e:   # noqa: BLE001  429/5xx/network: back off and retry
            err = e
            if not policy.retryable(e):
                raise
            last = attempt == policy.tries - 1
            if last and not policy.sleep_after_last:
                break
            if on_retry is not None and not last:
                on_retry(attempt, e)
            sleep(policy.wait(attempt, e))
    raise RetriesExhausted(err, policy.tries)


# ---------------------------------------------------------------------------------------------------- rate guard

LIMITS = {"input_tokens": 10_000_000, "output_tokens": 2_000_000, "requests": 13_000}   # per minute, Haiku 5.5


class RateGuard:
    """A sliding 60-second window over requests, input and output tokens, kept under ``share`` of ``limits``."""

    def __init__(self, limits=None, share=0.8, window=60.0, now=time.monotonic, sleep=time.sleep):
        self.cap = {k: v * share for k, v in (limits or LIMITS).items()}
        self.window, self._now, self._sleep = window, now, sleep
        self._ev = deque()            # (t, requests, input, output)
        self._lock = threading.Lock()

    def _sums(self, t):
        while self._ev and t - self._ev[0][0] > self.window:
            self._ev.popleft()
        return (sum(e[1] for e in self._ev), sum(e[2] for e in self._ev), sum(e[3] for e in self._ev))

    def before(self, est_in, est_out):
        """Block until one more call of this size fits; then count it (estimates, corrected by ``after``)."""
        while True:
            with self._lock:
                t = self._now()
                r, i, o = self._sums(t)
                if r + 1 <= self.cap["requests"] and i + est_in <= self.cap["input_tokens"] and \
                        o + est_out <= self.cap["output_tokens"] or not self._ev:
                    ev = [t, 1, est_in, est_out]
                    self._ev.append(ev)
                    return ev
                wait = max(0.05, self.window - (t - self._ev[0][0]))
            self._sleep(min(wait, 1.0))

    def after(self, ev, tokens_in, tokens_out):
        with self._lock:
            ev[2], ev[3] = tokens_in, tokens_out


# ----------------------------------------------------------------------------------------------------------- pool

def run_pool(fn, items, workers):
    """``[fn(x) for x in items]`` on a bounded thread pool of ``workers``; results in order."""
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max(1, min(int(workers), len(items)))) as ex:
        return list(ex.map(fn, items))


# --------------------------------------------------------------------------------------------------------- caller

def default_cache_key(model, system, user, schema, max_tokens, tag, effort):
    """The reply-cache key : sha256 of the call's arguments as sorted JSON."""
    return hashlib.sha256(json.dumps([model, system, user, schema, max_tokens, tag, effort],
                                     sort_keys=True).encode("utf-8")).hexdigest()


class Caller:
    """Direct JSON-schema calls with a bounded pool, a spend cap, retries with backoff, a JSONL call log with cost,
    and (with ``cache_path``) a reply cache on disk.

    - The log has one line per call, written as the call lands; a restart reads it back, so ``spent`` survives.
    - The cap is checked before each call; ``OverCap`` is raised once ``spent`` reaches it.
    - A cached call is keyed by (model, system, user, schema, max_tokens, tag, effort); a reply that parsed is stored
      as it lands, so after a kill or a container restart the same call is answered from disk at no cost. A reply
      that did not parse is not stored: a rerun asks it again.
    - Order on disk: a parsed reply's cache line is written *before* its log line, and carries a copy of that log
      line (``log``). A kill between the two leaves a cached call missing from the log; the next ``Caller`` on the same
      files appends the missing log line (matched on ``at``, ``model`` and ``tag``), so a resume never pays a call
      twice and the log still holds every paid call exactly once. A subclass that overrides :meth:`ask_uncached`
      without this keeps the old order (log, then cache).
    - ``prices`` is a price table (default :data:`FLAT_PRICES`, the normal rate without the long-prompt rate);
      ``retry`` a :class:`Retry` (default: the text-generation policy); ``client`` an ``anthropic.Anthropic`` or :class:`MockClient` (default: the real one, made on first use).
    - Timing: each log line has ``t0`` (when the call started) and ``latency_s`` (retries included); ``wait_s`` adds up
      the wall seconds spent inside :meth:`ask_many`.
    - ``meta``: an optional function ``tag -> dict`` whose keys are added to each log line (for example the driver's
      stage and the pole). It never changes a line's core keys or the cache key, so old logs and caches stay readable.
    """

    def __init__(self, log_path, cap_usd, pool=8, client=None, tries=4, sleep=time.sleep, cache_path=None,
                 prices=None, retry=None, timeout=180.0):
        self.log_path, self.cap, self.pool, self.tries, self._sleep = log_path, float(cap_usd), pool, tries, sleep
        self._client = client
        self.prices = FLAT_PRICES if prices is None else prices
        self.timeout = timeout
        self.retry = retry or Retry(**dict(TEXTGEN_RETRY, tries=tries))
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self.spent = 0.0
        self.n_calls = 0
        self.wait_s = 0.0
        self.meta = None
        for r in read_jsonl(log_path):   # a torn last line (kill, full disk) is skipped with a warning
            self.spent += r.get("cost_usd") or 0.0
            self.n_calls += 1
        self.cache_path = cache_path
        self.cache = {}
        self.hits = 0
        self._clock = threading.Lock()
        self._tls = threading.local()
        if cache_path and os.path.exists(cache_path):
            for r in read_jsonl(cache_path):   # a torn last reply is skipped (and asked again), never a stop
                self.cache[r["key"]] = r
            self._restore_log()

    @staticmethod
    def _log_id(row):
        return (row.get("at"), row.get("model"), row.get("tag"))

    def _restore_log(self):
        """Append the log line of every cached call that a kill left out of the log (cache written, log not yet)."""
        logged = set()
        if os.path.exists(self.log_path):
            logged = {self._log_id(r) for r in read_jsonl(self.log_path)}
        missing = [r["log"] for r in self.cache.values() if r.get("log") and self._log_id(r["log"]) not in logged]
        for row in sorted(missing, key=lambda x: x.get("at") or 0):
            self._record(row, row.get("cost_usd") or 0.0)

    # the client
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.environ["STUDYGATE_ANTHROPIC_KEY"], base_url=api_base(),
                                               max_retries=0, timeout=self.timeout)
        return self._client

    def cost(self, model, tokens_in, tokens_out, cache_read=0, cache_write=0):
        return cost_usd(model, tokens_in, tokens_out, cache_read, cache_write, prices=self.prices)

    @staticmethod
    def key(model, system, user, schema, max_tokens, tag, effort):
        return default_cache_key(model, system, user, schema, max_tokens, tag, effort)

    def params(self, model, system, user, schema, max_tokens, effort):
        return json_schema_params(model, system, user, schema, max_tokens, effort=effort, extra_body=True)

    def _create(self, model, system, user, schema, max_tokens, effort):
        p = self.params(model, system, user, schema, max_tokens, effort)
        return retry_call(lambda: self.client().messages.create(**p), self.retry, sleep=self._sleep)

    def check_cap(self):
        with self._lock:
            if self.spent >= self.cap:
                raise OverCap(f"API spend {self.spent:.4f} USD reached the cap {self.cap} USD")

    def _record(self, row, usd):
        with self._lock:
            self.spent += usd
            self.n_calls += 1
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def _add_meta(self, row, tag):
        """Add ``meta(tag)``'s keys that the line does not already have; a failing ``meta`` costs the keys, not the call."""
        if self.meta is None:
            return
        try:
            extra = self.meta(tag) or {}
        except Exception:   # noqa: BLE001
            return
        for k, v in extra.items():
            row.setdefault(k, v)

    def ask_uncached(self, model, system, user, schema, max_tokens=2000, tag=None, effort="low", grow_to=None):
        """One call (two when the reply is cut off at ``max_tokens`` and ``grow_to`` is larger), logged and priced."""
        self.check_cap()
        data = text = msg = None
        c = 0.0
        for limit in ([max_tokens] if not grow_to or grow_to <= max_tokens else [max_tokens, grow_to]):
            t0 = time.time()
            msg = self._create(model, system, user, schema, limit, effort)
            text = all_text(msg)
            u = usage_of(msg)
            c1 = self.cost(model, u["tokens_in"], u["tokens_out"], u["cache_read"], u["cache_write"])
            try:
                data = json.loads(text)
            except ValueError:
                data = None
            now = time.time()
            row = dict(at=now, model=model, tag=tag, tokens_in=u["tokens_in"], tokens_out=u["tokens_out"],
                       cost_usd=round(c1, 6), stop=msg.stop_reason, ok=data is not None, max_tokens=limit,
                       t0=int(t0 * 1000) / 1000, latency_s=round(now - t0, 3))   # t0 rounded down: never after at
            if u["cache_read"] or u["cache_write"]:
                row.update(cache_read=u["cache_read"], cache_write=u["cache_write"])
            self._add_meta(row, tag)
            c += c1
            k = getattr(self._tls, "cache_key", None)
            if k is not None and data is not None:
                self._store(k, tag, data, text, msg.stop_reason, log=row)   # cache first: a kill here repays nothing
            self._record(row, c1)
            if data is not None or msg.stop_reason != "max_tokens":
                break   # a reply cut off by the token limit is asked again once with ``grow_to``
        return dict(data=data, text=text, cost_usd=c, stop=msg.stop_reason)

    def ask(self, model, system, user, schema, max_tokens=2000, tag=None, effort="low", grow_to=None):
        if not self.cache_path:
            return self.ask_uncached(model, system, user, schema, max_tokens=max_tokens, tag=tag, effort=effort,
                                     grow_to=grow_to)
        k = self.key(model, system, user, schema, max_tokens, tag, effort)
        with self._clock:
            hit = self.cache.get(k)
        if hit is not None:
            with self._clock:
                self.hits += 1
            return dict(data=hit["data"], text=hit["text"], cost_usd=0.0, stop=hit.get("stop"), cached=True)
        self._tls.cache_key = k
        try:
            r = self.ask_uncached(model, system, user, schema, max_tokens=max_tokens, tag=tag, effort=effort,
                                  grow_to=grow_to)
        finally:
            self._tls.cache_key = None
        with self._clock:
            stored = k in self.cache
        if r.get("data") is not None and not stored:   # an ask_uncached override that does not store: the old order
            self._store(k, tag, r["data"], r["text"], r.get("stop"))
        return r

    def _store(self, k, tag, data, text, stop, log=None):
        """Write one reply-cache line (with a copy of its log line when given) and keep it in memory."""
        row = dict(key=k, tag=tag, data=data, text=text, stop=stop)
        if log is not None:
            row["log"] = log
        with self._clock:
            self.cache[k] = row
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")

    def ask_many(self, calls):
        """Run ``calls`` (dicts of ``ask``'s arguments) on the pool; results in order; a failure is returned as
        {"error": ...} so one bad call does not lose the rest. ``OverCap`` stops the run."""
        def one(c):
            try:
                return self.ask(**c)
            except OverCap:
                raise
            except Exception as e:   # noqa: BLE001
                return dict(data=None, error=repr(e)[:300], cost_usd=0.0)
        t = time.time()
        try:
            with ThreadPoolExecutor(self.pool) as ex:
                return list(ex.map(one, calls))
        finally:
            with self._lock:
                self.wait_s += time.time() - t


# --------------------------------------------------------------------------------------------- cache-priced client

class CachePricedClient:
    """Wraps a client: turns cache reads (``read_mult``) and cache writes (``write_mult``) into input-token
    equivalents in ``usage.input_tokens``, so a cost function that knows only input and output tokens prices the call
    right; the raw usage goes to ``self.usage_log``."""

    def __init__(self, inner, write_mult=CACHE_WRITE_FACTOR, read_mult=CACHE_READ_FACTOR):
        self.inner, self.write_mult, self.read_mult = inner, write_mult, read_mult
        self.usage_log = []
        self.messages = type("M", (), {"create": self._create})()

    def _create(self, **params):
        m = self.inner.messages.create(**params)
        u = usage_of(m)
        self.usage_log.append(dict(input=u["tokens_in"], cache_write=u["cache_write"], cache_read=u["cache_read"],
                                   output=u["tokens_out"]))
        m.usage.input_tokens = int(round(u["tokens_in"] + self.write_mult * u["cache_write"] +
                                         self.read_mult * u["cache_read"]))
        return m


# ----------------------------------------------------------------------------------------------------------- mock

def make_message(text, stop_reason="end_turn", tokens_in=100, tokens_out=50, category=None, cache_read=None,
                 cache_write=None):
    """A Messages API response object (SimpleNamespace) with one text block and usage. Cache fields are set only when
    given, as a real reply without caching may lack them."""
    usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out)
    if cache_read is not None:
        usage.cache_read_input_tokens = cache_read
    if cache_write is not None:
        usage.cache_creation_input_tokens = cache_write
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason,
                           stop_details=SimpleNamespace(category=category) if category else None, usage=usage)


class MockAPIError(RuntimeError):
    """An API error from :class:`MockClient`, with ``status_code`` (and ``response.headers`` for retry-after)."""

    def __init__(self, msg="overloaded", status_code=None, retry_after=None):
        super().__init__(msg)
        self.status_code = status_code
        self.response = SimpleNamespace(status_code=status_code,
                                        headers={} if retry_after is None else {"retry-after": str(retry_after)})


class MockClient:
    """A deterministic stand-in for ``anthropic.Anthropic`` (``messages.create`` only).

    - ``calls``: every request as sent (deep copies), in order; ``n``: how many ``create`` calls arrived.
    - ``reply``: the answer: a string (the same text every time), or ``reply(params, n) -> str | dict | message``
      (a dict is sent as JSON text; a message object as is). Default ``'{}'``.
    - ``usage``: (input, output) tokens, or ``usage(params, n, text) -> (input, output)``; ``cache_read`` and
      ``cache_write`` add the cache fields to every reply's usage.
    - ``fail_first``: the first N calls raise: ``RuntimeError(fail_msg)``, or :class:`MockAPIError` when
      ``fail_status`` or ``fail_retry_after`` is given.
    """

    def __init__(self, reply="{}", usage=(100, 20), cache_read=None, cache_write=None, fail_first=0,
                 fail_status=None, fail_retry_after=None, fail_msg="overloaded", stop_reason="end_turn"):
        self.calls, self.n = [], 0
        self.reply, self.usage, self.cr, self.cw = reply, usage, cache_read, cache_write
        self.fail, self.fail_status, self.fail_retry_after, self.fail_msg = int(fail_first), fail_status, \
            fail_retry_after, fail_msg
        self.stop_reason = stop_reason
        self._lock = threading.Lock()
        # ``messages.create`` calls ``self.create``, so a subclass can override ``create`` and call ``super().create``
        self.messages = SimpleNamespace(create=lambda **params: self.create(**params))

    def create(self, **params):
        with self._lock:
            self.n += 1
            n = self.n
            self.calls.append(copy.deepcopy(params))
            if self.fail > 0:
                self.fail -= 1
                if self.fail_status is None and self.fail_retry_after is None:
                    raise RuntimeError(self.fail_msg)   # a plain error, as a network failure looks
                raise MockAPIError(self.fail_msg, self.fail_status, self.fail_retry_after)
        out = self.reply(params, n) if callable(self.reply) else self.reply
        if not isinstance(out, (str, dict)):
            return out
        text = out if isinstance(out, str) else json.dumps(out)
        tin, tout = self.usage(params, n, text) if callable(self.usage) else self.usage
        return make_message(text, self.stop_reason, tin, tout, cache_read=self.cr, cache_write=self.cw)
