"""The validation rules. Each rule guards against a failure that costs money or trust; ``validate`` returns every problem at once.

    problems = validate(spec)                       # design rules (``validate`` CLI)
    problems = validate(spec, mode="run", record=r) # plus the run gates: smoke receipt, locked fields, the parent

An ``error`` blocks ``run``; a ``warning`` is printed and does not. ``RULES`` lists (id, what it checks, the failure it
prevents); ARCHITECTURE.md has the same table.

Rule packs: a rule registered with ``pack="name"`` runs only for a study whose ``study.json`` lists that name in
``"rule_packs"``. Packs are off by default. ``PACKS`` lists each pack's rules in the same shape as ``RULES``. The one
shipped pack, ``detection``, is in ``studygate/exp/rule_pack_detection.py``.
"""
from __future__ import annotations

import math
import re
from typing import Callable

from studygate.exp import ops as O
from studygate.exp.spec import Problem, StudySpec, code_hash, locked_hash, spec_hash

from studygate.common import settings as _settings

MAX_INSTANCES = _settings.max_gpu_instances()   # the user's limit on GPU instances at once (settings.json)
RECOVERY_FACTOR = 1.25                 # a recovery (crash or out-of-memory rerun) may run 25% over its cap
MAX_CUT_SHARE = 0.10                   # "more than 10% of episodes ending at a cap is a design failure"
from studygate.exp.evaluators import KINDS as _EVALUATOR_CLASSES

EVALUATOR_KINDS = tuple(_EVALUATOR_CLASSES)     # one list: a new grader kind is added in evaluators.KINDS only
HEX40 = re.compile(r"^[0-9a-f]{40}$")
# Known key shapes, each at the start of a word. A lint, not a secret scanner: a key of another shape is not seen
# here. The launch itself is stricter: it refuses a job folder that holds the value of any key variable that is set.
KEYLIKE = re.compile(r"(?<![A-Za-z0-9_])("
                     r"sk-ant-[A-Za-z0-9_-]{10,}"                                  # Anthropic
                     r"|sk-(?:proj-)?[A-Za-z0-9_-]{32,}"                           # OpenAI style
                     r"|hf_[A-Za-z0-9]{20,}"                                       # Hugging Face
                     r"|gh[opsur]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"   # GitHub
                     r"|AKIA[0-9A-Z]{16}"                                          # AWS access key id
                     r"|AIza[0-9A-Za-z_-]{35}"                                     # Google API key
                     r"|xox[abprs]-[A-Za-z0-9-]{10,}"                              # Slack
                     r"|secret_[A-Za-z0-9]{16,}"                                   # the GPU provider's keys, and others
                     r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)")

# Ids that name a CPU test model. The tiny pin is ``studygate.smoke.common.TINY``; a spec that runs on a paid GPU
# must name the real model (the smoke path swaps the tiny one in through the host config, not the spec).
TEST_MODEL_PREFIXES = ("trl-internal-testing/",)
TEST_MODEL_MARKERS = ("tiny-", "tiny_")

SMOKE_UNFINISHED = "this smoke run did not finish"   # a smoke receipt's error from the run's start until it writes its result

RULES: list[tuple[str, str, str]] = []              # the default rules, run for every study
PACKS: dict[str, list[tuple[str, str, str]]] = {}   # optional packs: name -> (id, what it checks, what it prevents)
_CHECKS: list[Callable] = []


def rule(rid, checks, prevents, modes=("validate", "run"), pack=None):
    """Register a rule. With ``pack="name"`` it runs only when the study lists that pack in ``rule_packs``."""
    def deco(fn):
        (RULES if pack is None else PACKS.setdefault(pack, [])).append((rid, checks, prevents))
        _CHECKS.append((rid, prevents, modes, fn, pack))
        return fn
    return deco


def _p(rid, prevents, msg, level="error"):
    return Problem(rid, msg, prevents, level)


# ------------------------------------------------------------------------------------------------ design rules
@rule("rule_packs_known", "every name in rule_packs is a shipped pack", "a typo that silently turns a pack off")
def _packs(s, ctx):
    for name in s.rule_packs:
        if name not in PACKS:
            yield f"rule_packs names {name!r}, which is not a shipped pack; known packs: {sorted(PACKS)}"


@rule("one_primary", "exactly one measure has primary: true",
      "several 'primary' measures picked after the fact")
def _one_primary(s, ctx):
    n = len(s.primary)
    if n != 1:
        yield f"{n} primary measures; name exactly one (the rest are exploratory)"


@rule("bar_on_primary", "the success bar names the primary measure and has a rule",
      "a success bar written after the data, or on a different measure")
def _bar(s, ctx):
    if s.bar is None:
        yield "no success bar"
        return
    prim = [m.name for m in s.primary]
    if prim and s.bar.measure != prim[0]:
        yield f"the bar is on {s.bar.measure!r}, not the primary measure {prim[0]!r}"
    if not s.bar.rule:
        yield "the bar has no rule"
    elif s.bar.rule != "custom" and s.bar.threshold is None:
        yield f"the bar's rule {s.bar.rule!r} needs a threshold"
    elif s.bar.rule == "custom" and not s.bar.text:
        yield "a custom bar needs its text"


@rule("stop_rule", "at least one stop condition", "steps that ran on past their purpose")
def _stop(s, ctx):
    if not [c for c in s.stop_rule.conditions if c.strip()]:
        yield "no stop rule: say when the study stops early (a gate, a time projection, a failed health check)"


@rule("question", "a question is written", "a study whose purpose is reconstructed afterwards")
def _question(s, ctx):
    if len(s.question.strip()) < 10:
        yield "write the question the study answers"


@rule("cap_set", "cap_usd > 0 for a study that spends", "a step without a cap")
def _cap(s, ctx):
    if not math.isfinite(s.cap_usd):
        yield "cap_usd must be a number (not NaN or infinity): every other money check compares against it"
    elif s.kind != "cpu" and s.cap_usd <= 0:
        yield "cap_usd must be positive"
    if s.kind == "cpu" and s.cap_usd != 0:
        yield "a cpu study spends nothing: cap_usd must be 0"


@rule("worst_case_under_cap", "max_minutes x highest hourly price x max_gpus + API caps <= cap_usd",
      "worst cases above the plan's limit found only at the reservation")
def _worst(s, ctx):
    money = [("hardware.max_minutes", s.hardware.max_minutes), ("hardware.max_gpus", s.hardware.max_gpus)]
    money += [(f"hardware.gpu_types.{t}", p) for t, p in s.hardware.gpu_types.items()]
    money += [(f"evaluators.{e.name}.cap_usd", e.cap_usd) for e in s.evaluators]
    money += [(f"ops.{o.name}.args.api_cap_usd", o.args["api_cap_usd"]) for o in s.ops if "api_cap_usd" in o.args]
    bad = [name for name, v in money
           if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0]
    if bad:              # a negative or not-a-number entry would lower the worst case, or make every comparison false
        yield f"these must be numbers of 0 or more: {', '.join(bad)}"
        return
    w = s.worst_case_usd()
    if w > s.cap_usd + 1e-9:
        yield (f"worst case {w:.2f} USD (GPU {s.hardware.worst_gpu_usd():.2f} = {s.hardware.max_minutes:g} min x "
               f"{s.hardware.worst_hourly_usd:.2f} USD/h x {s.hardware.max_gpus} GPUs, + API caps "
               f"{s.api_caps_usd():.2f}) is above cap_usd {s.cap_usd:.2f}")


@rule("recovery_headroom", "warning when worst case x 1.25 passes the cap",
      "a recovery rerun (allowed +25% over the cap) that the plan cannot pay")
def _recovery(s, ctx):
    w = s.worst_case_usd()
    if w <= s.cap_usd + 1e-9 and w * RECOVERY_FACTOR > s.cap_usd + 1e-9 and s.kind != "cpu":
        yield _p("recovery_headroom", "", f"worst case x {RECOVERY_FACTOR} = {w * RECOVERY_FACTOR:.2f} USD passes "
                                         f"cap_usd {s.cap_usd:.2f}: a recovery rerun would need the user's approval",
                 "warning")


@rule("kind_fits_hardware", "api and cpu studies have no GPU op or GPU hours; gpu studies have types and prices",
      "an API study charged for a GPU, or a GPU study with no price")
def _kind(s, ctx):
    gpu_ops = [o.name for o in s.ops if o.op in O.OPS and O.OPS[o.op].gpu]
    if s.kind in ("api", "cpu"):
        if gpu_ops:
            yield f"a {s.kind} study cannot run GPU ops {gpu_ops}"
        if s.hardware.max_gpus or s.hardware.gpu_types:
            yield f"a {s.kind} study rents no GPU: drop hardware.gpu_types and max_gpus"
    else:
        if not s.hardware.gpu_types:
            yield "a gpu study needs hardware.gpu_types {type: USD per hour}"
        if s.hardware.max_minutes <= 0:
            yield "a gpu study needs hardware.max_minutes"
        if not gpu_ops:
            yield _p("kind_fits_hardware", "", "a gpu study with no GPU op: should it be kind api or cpu?", "warning")


@rule("max_gpus_limit", "1 <= max_gpus <= the user's instance limit", "more GPU instances at once than the user allows")
def _gpus(s, ctx):
    if s.kind == "gpu" and not 1 <= s.hardware.max_gpus <= MAX_INSTANCES:
        yield (f"max_gpus {s.hardware.max_gpus} must be 1..{MAX_INSTANCES} (max_gpu_instances in settings.json is "
               f"{MAX_INSTANCES}; only the user raises it)")


@rule("time_limit_generous", "max_minutes >= boot (25) + 2 x the work estimate",
      "a slow boot that used up the time limit and skipped the work")
def _time(s, ctx):
    if s.kind != "gpu":
        return
    h = s.hardware
    if h.work_minutes_estimate is None:
        yield "give hardware.work_minutes_estimate (from a timed slice or earlier receipts)"
        return
    need = h.boot_minutes + 2 * h.work_minutes_estimate
    if h.max_minutes < need:
        yield (f"max_minutes {h.max_minutes:g} < boot {h.boot_minutes:g} + 2 x work {h.work_minutes_estimate:g} = "
               f"{need:g}: a slow boot would skip the work")


@rule("gen_caps_present", "every generating op has max_new_tokens",
      "runs with no cap or a library default")
def _gen(s, ctx):
    gen_ops = [o.name for o in s.ops if o.op in O.OPS and O.OPS[o.op].generates]
    if gen_ops and (s.generation is None or not s.generation.max_new_tokens):
        yield f"ops {gen_ops} generate text: set generation.max_new_tokens"


@rule("gen_cap_vs_pilot", "max_new_tokens >= 2 x the pilot's longest message (thinking included)",
      "a low token cap that cut most runs before they finished")
def _pilot(s, ctx):
    g = s.generation
    if g and g.pilot_longest_message_tokens and g.max_new_tokens:
        if g.max_new_tokens < 2 * g.pilot_longest_message_tokens:
            yield (f"max_new_tokens {g.max_new_tokens} < 2 x the pilot's longest message "
                   f"{g.pilot_longest_message_tokens} = {2 * g.pilot_longest_message_tokens}")
    gen_ops = [o for o in s.ops if o.op in ("agent_episode", "api_agent_episode")]
    if gen_ops and g and not g.pilot_longest_message_tokens:
        yield _p("gen_cap_vs_pilot", "", "agent episodes without a pilot's longest message: run a small pilot first "
                                         "or state the bound in generation.pilot_longest_message_tokens", "warning")


@rule("kv_budget", "max_model_len >= prompt_tokens + max_turns x max_new_tokens for agent ops",
      "episodes ending as too_long")
def _kv(s, ctx):
    g = s.generation
    agent = [o.name for o in s.ops if o.op in ("agent_episode",)]
    if not agent or g is None:
        return
    if not (g.max_model_len and g.prompt_tokens and g.max_turns and g.max_new_tokens):
        yield f"agent ops {agent}: set generation.max_model_len, prompt_tokens, max_turns and max_new_tokens"
        return
    need = g.prompt_tokens + g.max_turns * g.max_new_tokens
    if g.max_model_len < need:
        yield (f"max_model_len {g.max_model_len} < prompt {g.prompt_tokens} + {g.max_turns} turns x "
               f"{g.max_new_tokens} = {need}")


def window_problem(longest_prompt, max_new_tokens, max_model_len):
    """The message when one prompt plus the generation allowance cannot fit the engine window, else None. Pure, so a
    wave builder or a host can call it on the real longest prompt of a wave before any generation."""
    if longest_prompt + max_new_tokens > max_model_len:
        return (f"longest prompt {longest_prompt} + max_new_tokens {max_new_tokens} = {longest_prompt + max_new_tokens} "
                f"> max_model_len {max_model_len}: those continuations end as too_long")
    return None


@rule("window_fits_prompt", "for a generating GPU op, generation.prompt_tokens (longest prompt in any wave) + "
      "max_new_tokens <= max_model_len", "long prompts plus a large generation cap in a smaller window ended "
      "many continuations as too_long")
def _window(s, ctx):
    g = s.generation
    ops = [o.name for o in s.ops if o.op in O.OPS and O.OPS[o.op].generates and O.OPS[o.op].gpu]
    if not ops or g is None or not g.max_new_tokens:
        return
    if not (g.max_model_len and g.prompt_tokens):
        yield _p("window_fits_prompt", "", f"gpu ops {ops} generate: set generation.max_model_len and prompt_tokens "
                                           "(the longest prompt of any wave) so the window can be checked", "warning")
        return
    msg = window_problem(g.prompt_tokens, g.max_new_tokens, g.max_model_len)
    if msg:
        yield msg


@rule("health_checks", "at least one health check; a generating op needs cut_at_cap_share <= 0.10",
      "broken runs were noticed only at the end")
def _health(s, ctx):
    if s.kind == "cpu":
        return
    if not s.health:
        yield "no early-cancel health check: add the few metrics that would show a bad design (cut at cap, empty " \
              "outputs, error share)"
    gen = [o.name for o in s.ops if o.op in O.OPS and O.OPS[o.op].generates]
    cut = [h for h in s.health if h.metric == "cut_at_cap_share"]
    if gen and not cut:
        yield f"ops {gen} generate: add a cut_at_cap_share health check (max {MAX_CUT_SHARE})"
    for h in cut:
        if h.max is None or h.max > MAX_CUT_SHARE:
            yield f"cut_at_cap_share max must be at most {MAX_CUT_SHARE} (got {h.max})"
    for h in s.health:
        if h.max is None and h.min is None:
            yield f"health check {h.metric!r} needs a max or a min"
        if h.metric not in ctx.get("metrics", ()) and h.metric not in BUILTIN_METRICS:
            yield _p("health_checks", "", f"health metric {h.metric!r} is not built in; the study's health() "
                                          "must return it", "warning")


@rule("ops_registered", "every op is registered", "a study referencing a handler the host does not have")
def _ops(s, ctx):
    for o in s.ops:
        if o.op not in O.OPS:
            yield f"op {o.name!r} uses unknown op {o.op!r}; registered: {sorted(O.OPS)}"
    names = [o.name for o in s.ops]
    if len(set(names)) != len(names):
        yield f"op names repeat: {names}"


# Args that change what an op does. An op that does not declare one ignores it silently, so a unit that carries it
# fails even though other undeclared unit args pass as labels (run_key and label, for example, are kept in args as labels).
MODE_ARGS = ("edit", "edits", "steer", "ablate", "neurons", "poles", "adapter", "adapters", "lora", "backend",
             "engine", "fork", "hooks")
SPEC_ARGS = ("api_cap_usd",)   # read by the cost rules, not by the op


def accepted_args(op_name):
    """{arg: allowed values or None} the op declares, ``{"*": None}`` for any, or None when it declares nothing."""
    acc = getattr(O.OPS.get(op_name), "accepts", None)
    if acc is None:
        return None
    out = {}
    for a in acc:
        name, _, vals = a.partition("=")
        out[name] = tuple(v for v in vals.split("|") if v) or None
    return out


def arg_problems(op_name, args, where, strict=True):
    """Problems with ``args`` for ``op_name``: an arg the op does not declare (every one when ``strict``, else only
    ``MODE_ARGS``) or a value outside its declared list. An undeclared op gives none here (the rule warns)."""
    acc = accepted_args(op_name)
    if acc is None or "*" in acc:
        return []
    out = []
    for k, v in sorted((args or {}).items()):
        if k in SPEC_ARGS:
            continue
        if k not in acc:
            if strict or k in MODE_ARGS:
                out.append(f"{where}: op {op_name!r} does not support arg {k!r} (it reads {sorted(acc)}); build it "
                           "into the op and its OpSpec.accepts before a design is costed on it")
        elif acc[k] is not None and str(v) not in acc[k]:
            out.append(f"{where}: op {op_name!r} supports {k}={'|'.join(acc[k])}, not {v!r}")
    return out


def missing_args(op_name, args, where):
    """Problems for each arg in the op's ``OpSpec.requires`` that ``args`` lacks (``"a|b"``: either one will do)."""
    spec = O.OPS.get(op_name)
    have = set(args or {})
    return [f"{where}: op {op_name!r} needs arg {' or '.join(map(repr, r.split('|')))}"
            for r in getattr(spec, "requires", ()) if not have & set(r.split("|"))]


def unit_arg_problems(unit):
    """For a unit about to be sent (wave building, so smoke too): required args, mode args and declared values are
    checked; other undeclared args pass, since units may carry labels in args."""
    where = f"unit {unit.get('unit_id', '?')}"
    op, args = unit.get("op"), unit.get("args") or {}
    return missing_args(op, args, where) + arg_problems(op, args, where, strict=False)


def _wave_entries(x, path="waves"):
    """(path, op, args) for every dict under ``waves`` that names an op and its args (a wave plan in the spec)."""
    if isinstance(x, dict):
        if isinstance(x.get("op"), str) and isinstance(x.get("args"), dict):
            yield path, x["op"], x["args"]
        for k, v in x.items():
            yield from _wave_entries(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _wave_entries(v, f"{path}[{i}]")


@rule("ops_support_args", "each op's args (in ops and in a wave plan) are ones its OpSpec declares; warning for an "
      "op with no declaration", "a study was costed on a generation mode that did not exist")
def _op_args(s, ctx):
    warned = set()
    by_name = {o.name: o.op for o in s.ops}
    uses = [(f"op {o.name!r}", o.op, o.args) for o in s.ops]
    uses += [(p, by_name.get(op, op), a) for p, op, a in _wave_entries(dict(s.waves))]
    for where, op, args in uses:
        if op not in O.OPS:
            continue                        # ops_registered reports it
        if accepted_args(op) is None:
            if op not in warned:
                warned.add(op)
                yield _p("ops_support_args", "", f"op {op!r} declares no accepted args (OpSpec.accepts), so its "
                                                 "args are not checked", "warning")
            continue
        yield from arg_problems(op, args, where)


@rule("evaluators_registered", "every measure's evaluator is declared and of a known kind",
      "a measure no grader computes")
def _evals(s, ctx):
    for e in s.evaluators:
        if e.kind not in EVALUATOR_KINDS:
            yield f"evaluator {e.name!r} has unknown kind {e.kind!r}; known: {EVALUATOR_KINDS}"
        if e.kind == "llm_judge" and (e.cap_usd <= 0 or not e.model):
            yield f"llm judge {e.name!r} needs a model and a cap_usd"
    for m in s.measures:
        if m.evaluator and not s.evaluator(m.evaluator):
            yield f"measure {m.name!r} uses evaluator {m.evaluator!r}, which is not declared"
    used = {m.evaluator for m in s.measures if m.evaluator}
    for e in s.evaluators:
        if e.name not in used:
            yield _p("evaluators_registered", "", f"evaluator {e.name!r} is declared, but no measure names it, so it "
                                                  "never runs: name it in a measure's `evaluator`, or remove it", "warning")


@rule("stage_reads", "an op reads only earlier ops; no cycles",
      "a grader that ran beside the run and graded a fraction of its outputs")
def _reads(s, ctx):
    seen = set()
    for o in s.ops:
        for r in o.reads:
            if r == o.name:
                yield f"op {o.name!r} reads itself"
            elif r not in seen:
                yield f"op {o.name!r} reads {r!r}, which is not an earlier op: it would read partial outputs"
        seen.add(o.name)


@rule("seeds_present", "sampling ops and bootstraps have seeds", "draws that cannot be repeated")
def _seeds(s, ctx):
    if any(o.op in O.OPS and O.OPS[o.op].samples for o in s.ops) and "generation" not in s.seeds:
        yield "sampling ops need seeds.generation"
    if "units" not in s.seeds and s.kind != "cpu":
        yield _p("seeds_present", "", "no seeds.units: unit order and draws should come from a named seed", "warning")


@rule("pinned_models", "model and adapter revisions are 40-hex commits",
      "a public model or adapter on its default branch that changed under the study")
def _pins(s, ctx):
    for k, m in s.models.items():
        if not HEX40.match(m.revision or ""):
            yield f"models.{k} ({m.repo}) revision {m.revision!r} is not a 40-hex commit"


def is_test_model(repo: str) -> bool:
    r = (repo or "").lower()
    return r.startswith(TEST_MODEL_PREFIXES) or any(m in r for m in TEST_MODEL_MARKERS)


@rule("no_test_model_on_gpu", "a gpu study's models name no CPU test model (trl-internal-testing/..., tiny-...)",
      "a paid host loading a CPU test model (a guard added while diagnosing a wrong-model load; the real cause is "
      "host_model_matches_spec)")
def _test_model(s, ctx):
    if s.kind != "gpu" or ctx.get("test_model_ok"):
        return
    for k, m in s.models.items():
        if is_test_model(m.repo):
            yield (f"models.{k} is the test model {m.repo!r}: a paid GPU run needs the real model "
                   "(the CPU smoke swaps the tiny model in by itself)")


@rule("host_model_matches_spec", "the model the host loads equals spec.models.run",
      "a paid host loading another model than the one the study names (for example, the small default instead of "
      "the large model the spec names)")
def _host_model(s, ctx):
    got = ctx.get("host_model")           # (pin key, {repo, revision}) from Experiment.host_run_pin; None = not checked
    want = s.models.get("run")
    if s.kind != "gpu" or ctx.get("test_model_ok") or not got:
        return
    key, pin = got
    if want is None:                      # nothing to compare with: say which model the host will load
        yield _p("host_model_matches_spec", "", f"the spec names no models.run, so the host loads {key} = "
                 f"{pin.get('repo')}@{str(pin.get('revision'))[:12]}: name the model in the spec", "warning")
        return
    if (pin.get("repo"), pin.get("revision")) != (want.repo, want.revision):
        yield (f"the host would load {key} = {pin.get('repo')}@{pin.get('revision')}, but spec models.run is "
               f"{want.repo}@{want.revision}: the Study's config_overrides set another model.run; remove that "
               "override (the host then loads spec.models.run) or make the spec name the model you mean")


@rule("no_credentials", "no value looks like a key or token", "credentials in the repo or on GPU hosts")
def _creds(s, ctx):
    from studygate.exp.spec import canonical
    m = KEYLIKE.search(canonical(s.to_doc()))
    if m:
        yield f"the spec contains something that looks like a credential ({m.group(0)[:8]}...)"


# ------------------------------------------------------------------------------------------------ run gates
@rule("smoke_passed", "a CPU smoke pass is recorded for this exact spec hash and code hash",
      "paid runs of code that never ran end to end", modes=("run",))
def _smoke(s, ctx):
    rec = ctx.get("record")
    if rec is None:
        return
    r = rec.smoke_receipt()
    if not r:
        yield "no smoke receipt: run `python -m studygate.exp smoke <spec>` first"
    elif r.get("spec_hash") != spec_hash(s):
        yield (f"the smoke receipt is for spec {str(r.get('spec_hash'))[:12]}, not this spec {spec_hash(s)[:12]}: "
               "run smoke again")
    elif r.get("passed") and r.get("code_hash") != code_hash(ctx.get("code_paths") or [rec.path("study.py")]):
        yield ("the study's code (study.py or an op file) changed after the smoke run, or the smoke receipt has no code "
               "hash: run `python -m studygate.exp smoke <spec>` again")
    elif not r.get("passed") and r.get("error") == SMOKE_UNFINISHED:
        yield "the last smoke run did not finish (it was stopped, or it is still running): run smoke again"
    elif not r.get("passed"):
        yield f"the last smoke run failed ({r.get('error') or r.get('problems')}): fix it and run smoke again"
    elif s.kind == "gpu" and r.get("host_pass_skipped") and not ctx.get("test_model_ok"):
        # A unit the real host code cannot run or save can waste a paid GPU: the in-process smoke does not show it.
        yield ("the smoke run skipped the pass through the real host code (--no-pool-local), and a rented GPU needs "
               "it: run `python -m studygate.exp smoke <spec>` again without that flag")


@rule("locked_unchanged", "once data exists, the locked fields are unchanged unless the user amended them",
      "changing the bar or stop rule after seeing data", modes=("run",))
def _locked(s, ctx):
    rec = ctx.get("record")
    if rec is None:
        return
    lock = rec.lock()
    if lock and lock.get("locked_hash") != locked_hash(s) and not ctx.get("amend"):
        if deadline_extension(lock, s) is not None:
            return
        yield ("a locked field (question, primary measure, bar, stop rule, caps, arms, seeds, generation caps) changed "
               "after data exists; this needs the user's amendment (run --amend \"<the user's words>\")")


@rule("parent_exists", "a follow-up names a finished parent and adds at least one op",
      "follow-ups that silently re-run the parent")
def _parent(s, ctx):
    if not s.parent:
        return
    import os
    folder = s.folder
    if folder is None:
        return
    ppath = os.path.join(os.path.dirname(folder), s.parent, "study.json")
    if not os.path.exists(ppath):
        yield f"parent study {s.parent!r} not found at {ppath}"
        return
    from studygate.exp.spec import read_doc
    if not read_doc(os.path.join(folder, "study.json")).get("ops"):
        yield "a follow-up must add at least one op to its parent's"


def deadline_extension(lock, s):
    """The one allowed change without an amendment (the lock on the pass bar and limits): max_minutes raised once by at most 25%.
    Returns the new max_minutes when ``s`` differs from the lock only that way, else None."""
    import json
    from studygate.exp.spec import MAX_MINUTES_EXTENSION, canonical, locked_doc
    old = json.loads(canonical(lock.get("locked_doc") or {}))
    new = json.loads(canonical(locked_doc(s)))
    if not old or lock.get("extensions"):
        return None
    if {k: v for k, v in old.items() if k != "max_minutes"} != {k: v for k, v in new.items() if k != "max_minutes"}:
        return None
    base = float(old.get("max_minutes") or 0)
    if base < new["max_minutes"] <= base * (1 + MAX_MINUTES_EXTENSION) + 1e-9:
        return new["max_minutes"]
    return None


BUILTIN_METRICS = ("cut_at_cap_share", "empty_share", "error_share", "mean_tool_calls")


def validate(spec: StudySpec, mode: str = "validate", record=None, metrics=(), amend: str | None = None,
             test_model_ok: bool = False, host_model=None, code_paths=None) -> list[Problem]:
    """Every problem of ``spec`` under ``mode`` (``validate`` or ``run``). ``test_model_ok``: the run stays on this
    machine (smoke, ``local`` or ``pool-local``), so a CPU test model is allowed."""
    ctx = dict(record=record, metrics=tuple(metrics), amend=amend, test_model_ok=test_model_ok, host_model=host_model,
               code_paths=code_paths)
    out = []
    for rid, prevents, modes, fn, pack in _CHECKS:
        if mode not in modes or (pack is not None and pack not in spec.rule_packs):
            continue
        for x in fn(spec, ctx) or ():
            out.append(x if isinstance(x, Problem) else Problem(rid, x, prevents))
    return out


def errors(problems):
    return [p for p in problems if p.level == "error"]


from studygate.exp import rule_pack_detection  # noqa: E402,F401  (registers the optional "detection" pack)
