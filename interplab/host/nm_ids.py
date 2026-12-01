"""Parse, print and check the kit's IDs (stdlib only; runs on the host and in the sandbox).

Forms:

    neuron          L{layer}/N{index}                 L20/N5131
    MoE neuron      L{layer}/E{expert}/N{index}       L3/E7/N12        (parsed; nothing in the kit writes it)
    model key       {lowercased repo name}@{7 hex}    qwen3-4b@1cfa9a7
    run             {kind}-{YYYYMMDDTHHMMSS}-{4 hex}  trace-20261106T120000-3fa2

Every parser returns a small named tuple (or the string) and raises `IDError` (a ValueError) on anything that does not
print back to the same string, so padded, signed and malformed IDs never pass. Range checks run when the caller passes
the model's sizes, read from `model.config` (never hard-coded). `check_position(..., allow_zero=False)` rejects
position 0 (the attention sink) where it is not allowed.
"""
import datetime
import re
from typing import NamedTuple, Optional

_INT = r"(0|[1-9][0-9]*)"
_NEURON_RE = re.compile(rf"^L{_INT}/N{_INT}$")
_MOE_RE = re.compile(rf"^L{_INT}/E{_INT}/N{_INT}$")
_MODEL_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*@[0-9a-f]{7}$")
_REV_RE = re.compile(r"^[0-9a-f]{40}$")
_RUN_RE = re.compile(r"^(?P<kind>[a-z][a-z0-9_]*)-(?P<ts>[0-9]{8}T[0-9]{6})-(?P<hex>[0-9a-f]{4})$")


class IDError(ValueError):
    """An ID that does not have the expected form."""


class Neuron(NamedTuple):
    layer: int
    index: int
    expert: Optional[int] = None

    def __str__(self):
        return format_neuron(self.layer, self.index, self.expert)


class RunRef(NamedTuple):
    kind: str
    timestamp: str
    suffix: str


def _int_ok(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _check_range(layer, index, n_layers, n_neurons, s):
    if n_layers is not None and not layer < n_layers:
        raise IDError(f"{s!r}: layer {layer} out of range (model has {n_layers} layers)")
    if n_neurons is not None and not index < n_neurons:
        raise IDError(f"{s!r}: index {index} out of range (model has {n_neurons} neurons per layer)")


# ---- neurons ---------------------------------------------------------------------------------------------------
def format_neuron(layer, index, expert=None):
    """Print a neuron ID. `expert` gives the mixture-of-experts form."""
    for v in (layer, index) + (() if expert is None else (expert,)):
        if not _int_ok(v):
            raise IDError(f"neuron ID parts must be non-negative ints, got {layer!r}, {index!r}, {expert!r}")
    if expert is None:
        return f"L{layer}/N{index}"
    return f"L{layer}/E{expert}/N{index}"


def parse_neuron(s, n_layers=None, n_neurons=None, allow_moe=True):
    """Parse `L{layer}/N{index}` (or the reserved `L{layer}/E{expert}/N{index}`); range-check against model sizes."""
    if not isinstance(s, str):
        raise IDError(f"neuron ID must be a string, got {type(s).__name__}")
    m = _NEURON_RE.match(s)
    if m:
        layer, index, expert = int(m.group(1)), int(m.group(2)), None
    else:
        m = _MOE_RE.match(s)
        if not m or not allow_moe:
            raise IDError(f"not a neuron ID: {s!r} (want L{{layer}}/N{{index}}, zero-based, unpadded)")
        layer, expert, index = int(m.group(1)), int(m.group(2)), int(m.group(3))
    _check_range(layer, index, n_layers, n_neurons, s)
    return Neuron(layer, index, expert)


# ---- model keys ------------------------------------------------------------------------------------------------
def model_key(repo_id, revision):
    """`qwen3-4b@1cfa9a7` from ("Qwen/Qwen3-4B", "1cfa9a72..."): lowercased repo name, '@', first 7 hex digits.

    The revision must be a full 40-hex commit SHA, so every model key names a pinned revision."""
    if not isinstance(repo_id, str) or not repo_id or repo_id.endswith("/"):
        raise IDError(f"bad repo id {repo_id!r}")
    if not isinstance(revision, str) or not _REV_RE.match(revision):
        raise IDError(f"revision must be a full 40-hex commit SHA, got {revision!r}")
    key = f"{repo_id.split('/')[-1].lower()}@{revision[:7]}"
    return parse_model_key(key)


def parse_model_key(s):
    if not isinstance(s, str) or not _MODEL_KEY_RE.match(s):
        raise IDError(f"not a model key: {s!r} (want e.g. qwen3-4b@1cfa9a7)")
    return s


# ---- positions -------------------------------------------------------------------------------------------------
def check_position(pos, n_positions=None, allow_zero=True):
    """Absolute, zero-based position. allow_zero=False rejects position 0."""
    if not _int_ok(pos):
        raise IDError(f"position must be a non-negative int, got {pos!r}")
    if not allow_zero and pos == 0:
        raise IDError("position 0 is the attention sink: never a neuron node, ablation, steering or control site")
    if n_positions is not None and not pos < n_positions:
        raise IDError(f"position {pos} out of range (input has {n_positions} tokens)")
    return pos


# ---- runs ------------------------------------------------------------------------------------------------------
def format_run(kind, when, suffix):
    """`{kind}-{YYYYMMDDTHHMMSS}-{4 hex}`; `when` is a datetime (UTC), `suffix` 4 lowercase hex digits."""
    s = f"{kind}-{when.strftime('%Y%m%dT%H%M%S')}-{suffix}"
    parse_run(s)
    return s


def parse_run(s):
    m = _RUN_RE.match(s) if isinstance(s, str) else None
    if not m:
        raise IDError(f"not a run ID: {s!r} (want {{kind}}-{{YYYYMMDDTHHMMSS}}-{{4 hex}})")
    try:
        datetime.datetime.strptime(m.group("ts"), "%Y%m%dT%H%M%S")
    except ValueError as e:
        raise IDError(f"bad timestamp in run ID {s!r}: {e}") from None
    return RunRef(m.group("kind"), m.group("ts"), m.group("hex"))


def new_run_id(kind, now=None, rng=None):
    """A fresh run ID; pass `now` and `rng` (random.Random) to make it reproducible in tests."""
    import random
    now = now or datetime.datetime.now(datetime.timezone.utc)
    rng = rng or random.SystemRandom()
    return format_run(kind, now, f"{rng.getrandbits(16):04x}")
