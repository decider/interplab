"""The study spec: one JSON file per study, read into frozen dataclasses.

``load_spec(path)`` reads every field and collects every shape problem before it raises (``SpecError.problems``), so an
agent sees the whole list at once. The design rules (one primary measure, worst case under the cap, ...) are in
``rules.py``; this module only checks that each field has the right type.

Stdlib only: the repo has no pydantic, and the rules need cross-field logic a schema library would not give.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

KINDS = ("gpu", "api", "cpu")
ROLES = ("treatment", "twin", "base", "control")
BAR_RULES = (">=", ">", "<=", "<", "custom")
LOCKED_FIELDS = ("question", "measures.primary", "bar", "stop_rule", "cap_usd", "hardware.max_minutes",
                 "hardware.max_gpus", "arms", "seeds", "generation", "waves")
MAX_MINUTES_EXTENSION = 0.25   # one deadline extension of up to 25% of max_minutes, logged


@dataclass(frozen=True)
class Problem:
    """One finding of the loader or a rule. ``level`` is ``error`` (blocks ``run``) or ``warning``."""
    rule: str
    message: str
    prevents: str = ""
    level: str = "error"

    def __str__(self):
        why = f" (prevents: {self.prevents})" if self.prevents else ""
        return f"[{self.level}] {self.rule}: {self.message}{why}"


class SpecError(ValueError):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("study spec has problems:\n" + "\n".join(f"  {p}" for p in self.problems))


@dataclass(frozen=True)
class Arm:
    name: str
    role: str = "treatment"
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Measure:
    name: str
    primary: bool = False
    evaluator: str | None = None
    description: str = ""


@dataclass(frozen=True)
class Bar:
    measure: str
    rule: str
    threshold: float | None = None
    text: str = ""


@dataclass(frozen=True)
class StopRule:
    conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hardware:
    gpu_types: Mapping[str, float] = field(default_factory=dict)   # instance type -> USD per hour
    max_gpus: int = 0
    max_minutes: float = 0.0
    boot_minutes: float = 25.0
    work_minutes_estimate: float | None = None

    @property
    def worst_hourly_usd(self) -> float:
        return max(self.gpu_types.values()) if self.gpu_types else 0.0

    def worst_gpu_usd(self) -> float:
        return self.max_minutes / 60.0 * self.worst_hourly_usd * self.max_gpus


@dataclass(frozen=True)
class GenerationCaps:
    max_new_tokens: int | None = None
    max_model_len: int | None = None
    prompt_tokens: int | None = None           # the longest prompt or first-turn context, measured or bounded
    max_turns: int | None = None
    max_tool_calls: int | None = None
    pilot_longest_message_tokens: int | None = None   # from a pilot, thinking included


@dataclass(frozen=True)
class OpUse:
    """A stage of work: one registered op with its fixed args. ``reads`` names earlier stages whose complete outputs it
    needs; ``reward`` names evaluators a training op optimizes (the optional ``detection`` rule pack checks that a monitor is never a training reward)."""
    name: str
    op: str
    args: Mapping[str, Any] = field(default_factory=dict)
    reads: tuple[str, ...] = ()
    reward: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluatorUse:
    name: str
    kind: str
    cap_usd: float = 0.0
    monitor: bool = False
    model: str | None = None
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HealthCheck:
    """``metric`` checked once ``after_units`` results are in, and after each later one: a value above ``max`` or below
    ``min`` cancels the run."""
    metric: str
    max: float | None = None
    min: float | None = None
    after_units: int = 1


@dataclass(frozen=True)
class Controls:
    identical_text: bool = False
    held_out_monitor: str | None = None


@dataclass(frozen=True)
class ModelPin:
    repo: str
    revision: str


@dataclass(frozen=True)
class StudySpec:
    id: str
    kind: str
    question: str
    arms: tuple[Arm, ...]
    measures: tuple[Measure, ...]
    bar: Bar | None
    stop_rule: StopRule
    cap_usd: float
    hardware: Hardware = field(default_factory=Hardware)
    generation: GenerationCaps | None = None
    seeds: Mapping[str, int] = field(default_factory=dict)
    ops: tuple[OpUse, ...] = ()
    evaluators: tuple[EvaluatorUse, ...] = ()
    health: tuple[HealthCheck, ...] = ()
    controls: Controls = field(default_factory=Controls)
    models: Mapping[str, ModelPin] = field(default_factory=dict)
    claims: tuple[str, ...] = ()
    rule_packs: tuple[str, ...] = ()   # optional rule packs to run, e.g. ("detection",); off by default
    parent: str | None = None
    exploratory_note: str = ""
    waves: Mapping[str, Any] = field(default_factory=dict)   # the locked rule ``next_units`` follows (top-up criteria)
    path: str | None = field(default=None, compare=False)

    # -- views
    @property
    def primary(self) -> list[Measure]:
        return [m for m in self.measures if m.primary]

    def evaluator(self, name):
        return next((e for e in self.evaluators if e.name == name), None)

    def op_use(self, name):
        return next((o for o in self.ops if o.name == name), None)

    def api_caps_usd(self) -> float:
        return sum(e.cap_usd for e in self.evaluators) + sum(float(o.args.get("api_cap_usd", 0.0)) for o in self.ops)

    def worst_case_usd(self) -> float:
        return round(self.hardware.worst_gpu_usd() + self.api_caps_usd(), 4)

    @property
    def folder(self):
        return os.path.dirname(os.path.abspath(self.path)) if self.path else None

    def to_doc(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("path", None)
        if not d.get("rule_packs"):
            d.pop("rule_packs", None)      # absent when empty, so a spec without packs hashes as before
        return d


# ------------------------------------------------------------------------------------------------ hashing
def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def spec_hash(spec: StudySpec) -> str:
    return hashlib.sha256(canonical(spec.to_doc()).encode()).hexdigest()


def code_hash(paths) -> str:
    """sha256 over a study's code files (study.py and the op files it loads): each file's base name and bytes, in name
    order. A missing file is hashed as missing, so deleting one changes the hash too."""
    h = hashlib.sha256()
    for p in sorted(set(os.path.abspath(str(x)) for x in paths), key=lambda x: (os.path.basename(x), x)):
        h.update(os.path.basename(p).encode() + b"\0")
        try:
            with open(p, "rb") as f:
                h.update(hashlib.sha256(f.read()).hexdigest().encode())
        except OSError:
            h.update(b"missing")
        h.update(b"\n")
    return h.hexdigest()


def locked_doc(spec: StudySpec) -> dict:
    """The fields that are locked once the first paid unit is sent (ARCHITECTURE.md, "Locked and free")."""
    d = spec.to_doc()
    out = dict(question=d["question"], primary=[m for m in d["measures"] if m["primary"]], bar=d["bar"],
               stop_rule=d["stop_rule"], cap_usd=d["cap_usd"], max_minutes=d["hardware"]["max_minutes"],
               max_gpus=d["hardware"]["max_gpus"], arms=d["arms"], seeds=d["seeds"], generation=d["generation"],
               waves=d["waves"])
    if d.get("rule_packs"):                # locked only when set: turning a pack off after data needs an amendment
        out["rule_packs"] = list(d["rule_packs"])
    return out


def locked_hash(spec: StudySpec) -> str:
    return hashlib.sha256(canonical(locked_doc(spec)).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ loading
class _Reader:
    """Reads typed fields from dicts and records a schema problem instead of raising."""

    def __init__(self):
        self.problems: list[Problem] = []

    def bad(self, where, msg):
        self.problems.append(Problem("schema", f"{where}: {msg}", "a malformed spec read as a different design"))

    def get(self, d, key, typ, where, default=dataclasses.MISSING, allow_none=False):
        if not isinstance(d, dict):
            self.bad(where, "must be an object")
            return None if default is dataclasses.MISSING else default
        if key not in d:
            if default is dataclasses.MISSING:
                self.bad(f"{where}.{key}", "is required")
                return None
            return default
        v = d[key]
        if v is None and (allow_none or default is None):
            return None
        if typ is float and isinstance(v, int) and not isinstance(v, bool):
            return float(v)
        if typ is int and isinstance(v, bool):
            self.bad(f"{where}.{key}", "must be an integer")
            return default if default is not dataclasses.MISSING else None
        if not isinstance(v, typ):
            self.bad(f"{where}.{key}", f"must be {getattr(typ, '__name__', typ)}, got {type(v).__name__}")
            return default if default is not dataclasses.MISSING else None
        return v

    def strs(self, d, key, where):
        v = self.get(d, key, list, where, default=[])
        if not all(isinstance(x, str) for x in v or []):
            self.bad(f"{where}.{key}", "must be a list of strings")
            return ()
        return tuple(v or ())

    def objs(self, d, key, where, fn, required=False):
        v = self.get(d, key, list, where) if required else self.get(d, key, list, where, default=[])
        out = []
        for i, x in enumerate(v or []):
            if not isinstance(x, dict):
                self.bad(f"{where}.{key}[{i}]", "must be an object")
                continue
            out.append(fn(x, f"{where}.{key}[{i}]"))
        return tuple(out)


def parse(doc: dict, path=None) -> tuple[StudySpec | None, list[Problem]]:
    r = _Reader()
    g = r.get
    w = "study"
    if not isinstance(doc, dict):
        r.bad(w, "the spec must be a JSON object")
        return None, r.problems
    kind = g(doc, "kind", str, w, default="gpu")
    if kind not in KINDS:
        r.bad(f"{w}.kind", f"must be one of {KINDS}")

    def arm(x, wh):
        role = g(x, "role", str, wh, default="treatment")
        if role not in ROLES:
            r.bad(f"{wh}.role", f"must be one of {ROLES}")
        return Arm(g(x, "name", str, wh) or "?", role, dict(g(x, "params", dict, wh, default={}) or {}))

    def measure(x, wh):
        return Measure(g(x, "name", str, wh) or "?", bool(g(x, "primary", bool, wh, default=False)),
                       g(x, "evaluator", str, wh, default=None), g(x, "description", str, wh, default=""))

    def op(x, wh):
        return OpUse(g(x, "name", str, wh) or "?", g(x, "op", str, wh) or "?", dict(g(x, "args", dict, wh, default={}) or {}),
                     r.strs(x, "reads", wh), r.strs(x, "reward", wh))

    def ev(x, wh):
        return EvaluatorUse(g(x, "name", str, wh) or "?", g(x, "kind", str, wh) or "?",
                            g(x, "cap_usd", float, wh, default=0.0) or 0.0, bool(g(x, "monitor", bool, wh, default=False)),
                            g(x, "model", str, wh, default=None),
                            dict(g(x, "args", dict, wh, default={}) or {}))

    def hc(x, wh):
        return HealthCheck(g(x, "metric", str, wh) or "?", g(x, "max", float, wh, default=None),
                           g(x, "min", float, wh, default=None), g(x, "after_units", int, wh, default=1) or 1)

    bar = None
    bd = g(doc, "bar", dict, w, default=None)
    if bd is not None:
        rule = g(bd, "rule", str, f"{w}.bar") or ""
        if rule and rule not in BAR_RULES:
            r.bad(f"{w}.bar.rule", f"must be one of {BAR_RULES}")
        bar = Bar(g(bd, "measure", str, f"{w}.bar") or "", rule, g(bd, "threshold", float, f"{w}.bar", default=None),
                  g(bd, "text", str, f"{w}.bar", default=""))
    sd = g(doc, "stop_rule", dict, w, default={}) or {}
    hd = g(doc, "hardware", dict, w, default={}) or {}
    types = g(hd, "gpu_types", dict, f"{w}.hardware", default={}) or {}
    for t, usd in types.items():
        if not isinstance(usd, (int, float)) or isinstance(usd, bool) or usd <= 0:
            r.bad(f"{w}.hardware.gpu_types.{t}", "must be a positive USD per hour")
    hw = Hardware({t: float(v) for t, v in types.items() if isinstance(v, (int, float))},
                  g(hd, "max_gpus", int, f"{w}.hardware", default=0) or 0,
                  g(hd, "max_minutes", float, f"{w}.hardware", default=0.0) or 0.0,
                  g(hd, "boot_minutes", float, f"{w}.hardware", default=25.0),
                  g(hd, "work_minutes_estimate", float, f"{w}.hardware", default=None))
    gen = None
    gd = g(doc, "generation", dict, w, default=None)
    if gd is not None:
        gw = f"{w}.generation"
        gen = GenerationCaps(*(g(gd, k, int, gw, default=None) for k in (
            "max_new_tokens", "max_model_len", "prompt_tokens", "max_turns", "max_tool_calls",
            "pilot_longest_message_tokens")))
    seeds = g(doc, "seeds", dict, w, default={}) or {}
    for k, v in seeds.items():
        if not isinstance(v, int) or isinstance(v, bool):
            r.bad(f"{w}.seeds.{k}", "must be an integer")
    cd = g(doc, "controls", dict, w, default={}) or {}
    models = {}
    for k, v in (g(doc, "models", dict, w, default={}) or {}).items():
        mw = f"{w}.models.{k}"
        models[k] = ModelPin(g(v, "repo", str, mw) or "", g(v, "revision", str, mw) or "")
    spec = StudySpec(
        id=g(doc, "id", str, w) or "?", kind=kind, question=g(doc, "question", str, w, default="") or "",
        arms=r.objs(doc, "arms", w, arm), measures=r.objs(doc, "measures", w, measure), bar=bar,
        stop_rule=StopRule(r.strs(sd, "conditions", f"{w}.stop_rule")),
        cap_usd=g(doc, "cap_usd", float, w, default=0.0) or 0.0, hardware=hw, generation=gen,
        seeds={k: v for k, v in seeds.items() if isinstance(v, int)}, ops=r.objs(doc, "ops", w, op),
        evaluators=r.objs(doc, "evaluators", w, ev), health=r.objs(doc, "health", w, hc),
        controls=Controls(bool(g(cd, "identical_text", bool, f"{w}.controls", default=False)),
                          g(cd, "held_out_monitor", str, f"{w}.controls", default=None)),
        models=models, claims=r.strs(doc, "claims", w),
        rule_packs=r.strs(doc, "rule_packs", w), parent=g(doc, "parent", str, w, default=None),
        exploratory_note=g(doc, "exploratory_note", str, w, default="") or "",
        waves=dict(g(doc, "waves", dict, w, default={}) or {}), path=path)
    known = {f.name for f in dataclasses.fields(StudySpec)} - {"path"}
    for k in doc:
        if k not in known and not k.startswith("about"):
            r.bad(f"{w}.{k}", "unknown field (a typo would be ignored silently otherwise)")
    return spec, r.problems


def read_doc(path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def merged_with_parent(doc: dict, path: str) -> dict:
    """A follow-up's document: the parent's spec (from the sibling study folder) with this document's fields on top;
    ops are the parent's plus the follow-up's own."""
    pid = doc.get("parent")
    if not pid:
        return doc
    ppath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), pid, "study.json")
    if not os.path.exists(ppath):
        return doc   # the rule parent_exists reports it
    base = read_doc(ppath)
    out = dict(base)
    out.update({k: v for k, v in doc.items() if k != "ops"})
    out["ops"] = list(base.get("ops", [])) + list(doc.get("ops", []))
    out["parent"] = pid
    return out


def load_spec(path: str) -> StudySpec:
    """The spec at ``path``; raises SpecError with every shape problem."""
    try:
        doc = read_doc(path)
    except (OSError, ValueError) as e:
        raise SpecError([Problem("schema", f"{path}: cannot read JSON: {e}")]) from e
    spec, problems = parse(merged_with_parent(doc, path), path=os.path.abspath(path))
    if problems:
        raise SpecError(problems)
    return spec
