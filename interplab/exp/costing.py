"""The cost model from receipts: GPU minutes and USD of a study from measured phases, the time rule and the worst case.

    from interplab.exp import costing as C
    phases = [C.fixed("boot"), C.fixed("setup"),
              C.tokens("generate", 640_000, (100.0, 50.0), source="a timed slice"),
              C.minutes("analysis on the host", 2.0, slow=4.0, source="a timed slice"),
              C.fixed("fetch_close")]
    m = C.cost_model(phases, "gpu_1x_h100_pcie")   # expected, slow, work, max_minutes_by_rule, worst_usd
    print(C.note(m))

Every number comes from ``receipts.json`` (one row per measured phase, rate or price, with its source) or is
passed in with its own ``source``. ``boot`` is not work: the time rule is max_minutes = 25-minute boot + 2 x the
expected work, rounded up. A study may return its phases from ``Experiment.cost_phases()``; ``python -m interplab.exp
cost`` then prints this model beside the spec's worst case.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

RECEIPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "receipts.json")
RULE_BOOT_MINUTES = 25.0       # 25-minute boot + twice the work
RULE_WORK_FACTOR = 2.0
BOOT = "boot"


class Receipts:
    """The measured rows of ``receipts.json``: minutes per phase, tokens per second, USD per hour."""

    def __init__(self, doc: dict, path: str | None = None):
        self.doc, self.path = doc, path
        self.minutes = dict(doc.get("minutes") or {})
        self.rates = dict(doc.get("rates_tok_s") or {})
        self.prices = dict(doc.get("hourly_usd") or {})

    @classmethod
    def load(cls, path: str | None = None) -> "Receipts":
        path = path or RECEIPTS_PATH
        with open(path) as fh:
            return cls(json.load(fh), path)

    def _row(self, table: dict, kind: str, name: str) -> dict:
        if name not in table:
            raise KeyError(f"no {kind} receipt {name!r}; known: {sorted(table)}")
        return table[name]

    def phase(self, name: str) -> tuple[float, float, str]:
        r = self._row(self.minutes, "minutes", name)
        return float(r["expected"]), float(r["slow"]), r["source"]

    def rate(self, name: str) -> tuple[float, float, str]:
        r = self._row(self.rates, "rate", name)
        return float(r["expected"]), float(r["slow"]), r["source"]

    def hourly(self, gpu_type: str) -> tuple[float, str]:
        r = self._row(self.prices, "price", gpu_type)
        return float(r["usd"]), r["source"]

    def rows(self):
        """(table, name, row) for every receipt (tests check each cites files that exist)."""
        for table in ("minutes", "rates_tok_s", "hourly_usd"):
            for name, row in (self.doc.get(table) or {}).items():
                yield table, name, row


@dataclass(frozen=True)
class Phase:
    """One part of a session. ``kind``: ``fixed`` (minutes from a receipt), ``minutes`` (given minutes) or ``tokens``
    (``n`` tokens at a receipt rate or a given rate)."""
    kind: str
    label: str
    receipt: str | None = None
    n: float = 0.0
    expected: float | None = None
    slow: float | None = None
    source: str = ""
    times: int = 1
    extra: dict = field(default_factory=dict, compare=False)


def fixed(name: str, times: int = 1, label: str | None = None) -> Phase:
    """A phase measured in ``receipts.json`` minutes (``boot``, ``setup``, ``close`` ...)."""
    return Phase("fixed", label or name, receipt=name, times=int(times))


def minutes(label: str, expected: float, slow: float | None = None, source: str = "", times: int = 1) -> Phase:
    """A phase with minutes the study measured itself (a timed slice); ``source`` names where they come from."""
    if not source:
        raise ValueError(f"phase {label!r}: give the source of its minutes")
    return Phase("minutes", label, expected=float(expected), slow=float(expected if slow is None else slow),
                 source=source, times=int(times))


def tokens(label: str, n_tokens: float, rate, slow_tokens: float | None = None, source: str = "") -> Phase:
    """``n_tokens`` (slow case ``slow_tokens``) at ``rate``: a ``rates_tok_s`` receipt name, or (expected, slow) tok/s
    with a ``source``."""
    if isinstance(rate, str):
        return Phase("tokens", label, receipt=rate, n=float(n_tokens),
                     extra=dict(slow_tokens=None if slow_tokens is None else float(slow_tokens)))
    exp, slow = (rate, rate) if isinstance(rate, (int, float)) else rate
    if not source:
        raise ValueError(f"phase {label!r}: a rate not from receipts.json needs its source")
    return Phase("tokens", label, n=float(n_tokens), expected=float(exp), slow=float(slow), source=source,
                 extra=dict(slow_tokens=None if slow_tokens is None else float(slow_tokens)))


def _phase_minutes(p: Phase, R: Receipts) -> dict:
    if p.kind == "fixed":
        e, s, src = R.phase(p.receipt)
    elif p.kind == "minutes":
        e, s, src = p.expected, p.slow, p.source
    elif p.kind == "tokens":
        if p.receipt:
            re_, rs, src = R.rate(p.receipt)
        else:
            re_, rs, src = p.expected, p.slow, p.source
        n_slow = p.extra.get("slow_tokens") or p.n
        e, s = p.n / re_ / 60.0, n_slow / rs / 60.0
        src = f"{p.n:,.0f} tokens (slow {n_slow:,.0f}) at {re_:g} / {rs:g} tok/s: {src}"
    else:
        raise ValueError(f"unknown phase kind {p.kind!r}")
    return dict(label=p.label, kind=p.kind, receipt=p.receipt, times=p.times, expected_min=round(e * p.times, 3),
                slow_min=round(s * p.times, 3), source=src)


def estimate(phases, receipts: Receipts | None = None) -> dict:
    """Expected and slow minutes per phase and in all; ``work`` is everything but the boot."""
    R = receipts or Receipts.load()
    rows = [_phase_minutes(p, R) for p in phases]
    out = dict(phases=rows)
    for case in ("expected", "slow"):
        total = sum(r[f"{case}_min"] for r in rows)
        boot = sum(r[f"{case}_min"] for r in rows if r["kind"] == "fixed" and r["receipt"] == BOOT)
        out[case] = dict(session_min=round(total, 2), boot_min=round(boot, 2), work_min=round(total - boot, 2))
    return out


def max_minutes_by_rule(work_minutes: float, boot_minutes: float = RULE_BOOT_MINUTES) -> int:
    """The time rule: a 25-minute boot plus twice the work, rounded up to a whole minute."""
    return int(math.ceil(boot_minutes + RULE_WORK_FACTOR * float(work_minutes) - 1e-9))


def worst_usd(max_minutes: float, hourly_usd: float, gpus: int = 1) -> float:
    """The worst case at a time limit: every GPU billed for the whole ``max_minutes``."""
    return round(float(max_minutes) / 60.0 * float(hourly_usd) * int(gpus), 4)


def cost_model(phases, hourly, gpus: int = 1, max_minutes: float | None = None,
               receipts: Receipts | None = None) -> dict:
    """The whole model. ``hourly``: a GPU type from ``receipts.json``, a list of allowed types (the priciest counts),
    or a USD-per-hour number. ``max_minutes``: the study's limit, checked against the rule (default: the rule's)."""
    R = receipts or Receipts.load()
    if isinstance(hourly, str):
        hourly = [hourly]
    if isinstance(hourly, (list, tuple)):
        priced = {t: R.hourly(t) for t in hourly}
        gpu_type = max(priced, key=lambda t: priced[t][0])
        usd_h, price_src = priced[gpu_type]
    else:
        gpu_type, usd_h, price_src = None, float(hourly), "given"
    est = estimate(phases, R)
    boot_in = any(p.kind == "fixed" and p.receipt == BOOT for p in phases)       # a study that attaches to a warm host has no boot phase: the rule has no boot allowance
    rule = max_minutes_by_rule(est["expected"]["work_min"], RULE_BOOT_MINUTES if boot_in else 0.0)
    limit = float(rule if max_minutes is None else max_minutes)
    out = dict(est, boot_allowance_min=RULE_BOOT_MINUTES if boot_in else 0.0, gpu_type=gpu_type, hourly_usd=usd_h, price_source=price_src, gpus=int(gpus),
               max_minutes_by_rule=rule, max_minutes=limit, meets_rule=bool(limit + 1e-9 >= rule),
               slow_fits=bool(est["slow"]["session_min"] <= limit + 1e-9),
               expected_usd=round(est["expected"]["session_min"] / 60.0 * usd_h * gpus, 4),
               slow_usd=round(est["slow"]["session_min"] / 60.0 * usd_h * gpus, 4),
               worst_usd=worst_usd(limit, usd_h, gpus), receipts_file=os.path.relpath(R.path) if R.path else None)
    return out


def note(m: dict) -> str:
    """A short plain-text cost note a study can paste into its plan note."""
    e, s = m["expected"], m["slow"]
    lines = [f"Cost (interplab/exp/costing.py, receipts in {m.get('receipts_file') or 'receipts.json'}):",
             f"- Expected: {e['session_min']:.1f} min ({e['work_min']:.1f} work + {e['boot_min']:.1f} boot), "
             f"{m['expected_usd']:.2f} USD; slow: {s['session_min']:.1f} min, {m['slow_usd']:.2f} USD.",
             f"- Time limit: max_minutes {m['max_minutes']:g}; the time rule is boot allowance + 2 x work: {m.get('boot_allowance_min', 25.0):g} + 2 x {e['work_min']:.1f} gives "
             f"{m['max_minutes_by_rule']}" + ("" if m["meets_rule"] else " (the limit is BELOW the rule)") +
             ("" if m["slow_fits"] else "; the slow case does not fit the limit") + ".",
             f"- Worst case: {m['max_minutes']:g} min x {m['hourly_usd']:.2f} USD/h"
             + (f" ({m['gpu_type']})" if m.get("gpu_type") else "") + f" x {m['gpus']} GPU(s) = {m['worst_usd']:.2f} USD.",
             "- Phases:"]
    for r in m["phases"]:
        times = f" x {r['times']}" if r["times"] != 1 else ""
        lines.append(f"  - {r['label']}{times}: {r['expected_min']:.1f} / {r['slow_min']:.1f} min ({r['source']})")
    return "\n".join(lines)
