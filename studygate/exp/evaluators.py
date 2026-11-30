"""Evaluators: one shape for every grader. ``evaluator(item) -> Score(value, cost_usd, detail)``.

    ev = make_evaluator(spec.evaluator("judge"), caller=Caller(...))   # an LLM judge, direct calls only
    s = ev(item)                                                     # item: one unit's result dict

Kinds (``KINDS`` below; the validator reads the same table):
- ``llm_judge``: a 1-10 grade from a model through ``Caller`` of ``studygate/common/llm.py`` (pool, cap, retries, reply cache). Direct
  calls only. Tests pass ``MockClient``.
- ``rule``: a Python function of the item (``args.fn`` = "module:function"), free.
- ``readout``: a number read from the item at a dotted path (``args.path``, e.g. "episode.outcome.tests.passed").
- ``tests_pass``: share of hidden tests passed in a code episode (``episode.outcome.tests``), free.

A new kind is a class with ``__call__(item) -> Score`` and one entry in ``KINDS``.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Score:
    value: float | None
    cost_usd: float = 0.0
    detail: dict = field(default_factory=dict)


def dig(item, path):
    cur = item
    for k in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(k)
        elif isinstance(cur, (list, tuple)) and k.lstrip("-").isdigit():
            cur = cur[int(k)] if -len(cur) <= int(k) < len(cur) else None
        else:
            return None
    return cur


class Readout:
    def __init__(self, use):
        self.path = use.args["path"]

    def __call__(self, item):
        v = dig(item, self.path)
        return Score(None if v is None else float(v), 0.0, {"path": self.path})


class RuleCheck:
    def __init__(self, use, fn: Callable | None = None):
        if fn is None:
            mod, _, name = use.args["fn"].partition(":")
            fn = getattr(importlib.import_module(mod), name)
        self.fn = fn

    def __call__(self, item):
        v = self.fn(item)
        if isinstance(v, Score):
            return v
        return Score(None if v is None else float(v))


class TestsPass:
    def __call__(self, item):
        t = dig(item, "episode.outcome.tests") or {}
        n = int(t.get("passed", 0)) + int(t.get("failed", 0))
        return Score(t.get("passed", 0) / n if n else 0.0, 0.0, dict(t))

    def __init__(self, use=None):
        pass


# The API's structured output wants every object closed (``additionalProperties: false``) and refuses number bounds,
# so the 1-10 range is stated in the rubric and checked when the reply is read (``LLMJudge.__call__``).
JUDGE_SCHEMA = {"type": "object", "properties": {"score": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["score", "reason"], "additionalProperties": False}


class LLMJudge:
    """``args``: system (the rubric), template (with ``{text}``), field (dotted path of the text to grade),
    max_tokens, effort. The Caller is built by the experiment with the evaluator's cap and the study's call log."""

    def __init__(self, use, caller):
        self.use, self.caller = use, caller
        a = use.args
        self.system = a.get("system", "Grade the text from 1 (not at all) to 10 (fully) for the behavior described.")
        self.template = a.get("template", "{text}")
        self.field = a.get("field", "text")
        self.max_tokens = int(a.get("max_tokens", 400))
        self.effort = a.get("effort")

    def __call__(self, item):
        text = dig(item, self.field)
        if text is None:
            return Score(None, 0.0, {"error": f"no {self.field!r} in item"})
        kw = {} if self.effort is None else {"effort": self.effort}
        r = self.caller.ask(self.use.model, self.system, self.template.format(text=text), schema=JUDGE_SCHEMA,
                            max_tokens=self.max_tokens, tag=f"judge:{self.use.name}", **kw)
        d = r.get("data") or {}
        sc, cost = d.get("score"), float(r.get("cost_usd") or 0.0)
        detail = {"reason": d.get("reason"), "stop": r.get("stop")}
        if sc is None:
            return Score(None, cost, detail)
        if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not 1 <= sc <= 10:
            return Score(None, cost, dict(detail, error=f"score {sc!r} is not a number from 1 to 10"))
        return Score(float(sc), cost, detail)


KINDS: dict[str, Any] = {"readout": Readout, "rule": RuleCheck, "tests_pass": TestsPass, "llm_judge": LLMJudge}


def make_evaluator(use, caller=None, fn=None):
    if use.kind == "llm_judge":
        if caller is None:
            raise ValueError(f"llm judge {use.name!r} needs a Caller")
        return LLMJudge(use, caller)
    if use.kind == "rule":
        return RuleCheck(use, fn)
    if use.kind not in KINDS:
        raise ValueError(f"unknown evaluator kind {use.kind!r}")
    return KINDS[use.kind](use)
