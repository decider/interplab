"""The operation registry, sandbox side: what the validator, the cost model and the compute layer know about each
operation ("op") a study's units can ask for.

The ops themselves run in ``interplab/host/nm_exp_ops.py`` (on the GPU host, or on this machine for the local
backend) behind one order kind, ``exp_ops``. Ops with ``gpu=False`` run on this machine (``compute.ApiCompute``).

Built in: ``echo``, ``generate``, ``agent_episode``, ``api_agent_episode``, ``record``, ``ablate``, ``steer``,
``score_text`` and ``trace``.

**Your own ops.** A study adds an op in two places, both inside its own folder:

1. the host side, a file beside ``study.py`` (say ``my_ops.py``) that defines
   ``EXP_OPS = {"my_op": fn}`` with ``fn(unit, ctx) -> (json_dict, arrays_or_None)``;
2. the sandbox side, in ``study.py``::

       from interplab.exp.ops import OpSpec, register_op
       register_op(OpSpec("my_op", about="what it does", accepts=("texts", "k"), requires=("texts",)))

       class Study(Experiment):
           op_files = ("my_ops.py",)      # shipped to the GPU host and loaded there

The smoke test runs the op through the same code as the host does, so an op the host cannot run or save fails on
this machine, before any paid unit. See ``docs/ARCHITECTURE.md``, "Your own operations".
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Callable

ORDER_KIND = "exp_ops"
HOST_MODULE = "nm_exp_ops"


@dataclass(frozen=True)
class OpSpec:
    name: str
    generates: bool = False        # samples text: needs generation caps and a cut-at-cap health check
    gpu: bool = True               # needs the model host; False runs on this machine (API calls, rule checks)
    trains: bool = False           # changes weights (the optional detection rule pack checks its reward)
    samples: bool = False          # draws random numbers: needs a seed
    outputs: tuple[str, ...] = ("json",)
    minutes_per_unit: Callable[[dict], float] = field(default=lambda args: 1.0, compare=False)
    about: str = ""
    accepts: tuple[str, ...] | None = None   # unit args the op reads ("name" or "name=v1|v2"; "*" any); None: undeclared
    requires: tuple[str, ...] = ()          # unit args the op cannot run without ("a|b": either one)
    # the result files one unit writes, from its args, when they depend on them (``trace`` writes an npz only with
    # ``save_full``); None: ``outputs``. The pool waits for every file named here, so it must match what the op writes.
    outputs_of: Callable[[dict], tuple[str, ...]] | None = field(default=None, compare=False)

    def unit_outputs(self, args: dict) -> tuple[str, ...]:
        return tuple(self.outputs_of(args or {})) if self.outputs_of is not None else self.outputs


OPS: dict[str, OpSpec] = {}


def register_op(spec: OpSpec) -> OpSpec:
    """Add an op to the registry. Registering the same spec twice is fine (a study file imported twice); a different
    spec under a name already taken is an error."""
    if spec.name in OPS and OPS[spec.name] != spec:
        raise ValueError(f"op {spec.name!r} is already registered")
    OPS[spec.name] = spec
    return spec


for _s in (
    OpSpec("echo", gpu=False, about="returns its args (tests and plumbing checks)"),
    OpSpec("generate", generates=True, samples=True, about="sample replies for chat prompts; keeps thinking and "
                                                           "whether each reply hit max_new_tokens"),
    OpSpec("agent_episode", generates=True, samples=True,
           about="multi-turn episode: a model, a tool environment (file_workspace, code_sandbox) and limits"),
    OpSpec("api_agent_episode", generates=True, gpu=False, samples=True,
           about="the same episode loop with an API model as the policy (direct calls only)"),
    OpSpec("record", outputs=("json", "npz"), about="teacher-forced pass that captures MLP neuron activations"),
    OpSpec("ablate", about="logit margins with neurons set to a baseline"),
    OpSpec("steer", about="logit margins with neurons set or shifted"),
    OpSpec("score_text", about="peak activation of chosen neurons on given texts"),
    OpSpec("trace", samples=True, outputs=("json", "npz"),
           outputs_of=lambda args: ("json", "npz") if args.get("save_full") else ("json",),
           about="which neurons push the next token toward a target (activation x gradient), with a zeroing check "
                 "against random neurons"),
):
    register_op(_s)

BUILTIN = frozenset(OPS)

# The unit arguments each built-in op reads (rule ``ops_support_args``). "name=a|b" limits the values; "*" takes any.
for _name, _acc in dict(
        echo=("*",),
        generate=("prompts", "max_new_tokens", "temperature", "n", "enable_thinking", "backend=hf"),
        agent_episode=("env", "task", "limits", "temperature", "enable_thinking", "backend=hf"),
        api_agent_episode=("model", "effort", "env", "task", "limits"),
        record=("texts", "layers", "neurons", "reduce=max|mean|last|none", "inputs", "chunk_tokens",
                "dtype=float16|float32"),
        ablate=("prompts", "targets", "foils", "neurons", "baseline"),
        steer=("prompts", "targets", "foils", "neurons", "mode=set|add", "value", "scope"),
        score_text=("texts", "neurons"),
        trace=("prompts", "targets", "foils", "layers", "rule=gxa|relp", "top_k", "save_full", "enable_thinking")).items():
    OPS[_name] = replace(OPS[_name], accepts=_acc)

# The args each built-in op cannot run without: a unit that lacks one fails when its wave is built, not on the host.
for _name, _req in dict(
        generate=("prompts", "max_new_tokens"),
        agent_episode=("env", "task", "limits"),
        api_agent_episode=("model", "env", "task", "limits"),
        record=("texts|inputs",),
        ablate=("prompts", "targets", "foils", "neurons"),
        steer=("prompts", "targets", "foils", "neurons", "value"),
        score_text=("texts", "neurons"),
        trace=("prompts", "targets")).items():
    OPS[_name] = replace(OPS[_name], requires=_req)


def host_ops() -> set[str]:
    """Op names the built-in host file implements (read without importing torch)."""
    from interplab.host import nm_exp_ops
    return set(nm_exp_ops.OPS)


def module_name(path: str) -> str:
    """The module name a plug-in file gets on the host: its file name without ``.py``."""
    return os.path.splitext(os.path.basename(path))[0]


def plugin_problems(paths) -> list[str]:
    """What is wrong with a study's op files, as plain messages: a missing file, a name that would shadow a kit host
    file, or a file with no ``EXP_OPS``/``EXP_BATCH_OPS`` table. Reads the files as text; nothing is imported."""
    import ast
    from interplab.infra.backends import host_files
    taken = {module_name(p) for p in host_files()} | {"runner", "spec", "job"}
    out, seen = [], set()
    for p in paths:
        name = module_name(p)
        if not os.path.exists(p):
            out.append(f"op file {p} does not exist")
            continue
        if not p.endswith(".py") or not name.isidentifier():
            out.append(f"op file {os.path.basename(p)}: needs a .py name that is a Python identifier")
        if name in taken or name in seen:
            out.append(f"op file {os.path.basename(p)}: the name {name!r} is already used by a host file; rename it")
        seen.add(name)
        try:
            tree = ast.parse(open(p).read(), filename=p)
        except SyntaxError as e:
            out.append(f"op file {os.path.basename(p)} does not parse: {e}")
            continue
        tables = {t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
                  for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
        if not tables & {"EXP_OPS", "EXP_BATCH_OPS"}:
            out.append(f"op file {os.path.basename(p)} defines neither EXP_OPS nor EXP_BATCH_OPS")
        out += [f"op file {m} (a file sent to the GPU host may not import interplab or name a key variable; see "
                "interplab/infra/gpu_session.py, host_file_problems)" for m in _host_check(p)]
    return out


def _host_check(path):
    """What the pre-launch check would refuse in this op file, found now and not at the launch."""
    from interplab.common.hostcfg import HOST_CONFIG
    from interplab.host import nm_config
    from interplab.infra import gpu_session
    return gpu_session.host_file_problems(path, nm_config.load(HOST_CONFIG, test=False)["host.key_vars"])
