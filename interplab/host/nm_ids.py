"""Parse, print and check every ID of the two ID contracts (stdlib only; runs on the host and in the sandbox).

Forms:

    neuron          L{layer}/N{index}                 L20/N5131
    MoE neuron      L{layer}/E{expert}/N{index}       L3/E7/N12        (reserved: parsed, never written in Phase 1)
    model key       {lowercased repo name}@{7 hex}    qwen3-4b@1cfa9a7
    global neuron   {model_key}:{neuron_id}           qwen3-4b@1cfa9a7:L3/N100
    pole            pos | neg
    graph nodes     {neuron_id}@{pos}, tok@{pos}, out, rest/L{layer}@{pos}
    label           {neuron_id}:{pole}:v{version}     L3/N100:neg:v2   (version >= 1)
    case            c{n:06d}                          c000042
    graph           {case_id}.g{k}                    c000042.g1       (k >= 1)
    group, motif    grp{n:05d}, mot{n:04d}
    run             {kind}-{YYYYMMDDTHHMMSS}-{4 hex}  trace-20261106T120000-3fa2

Every parser returns a small named tuple and raises `IDError` (a ValueError) on anything that does not print back to
the same string, so padded, signed and malformed IDs never pass. Range checks run when the caller passes the model's
sizes, read from `model.config` (never hard-coded). Position 0 is valid in a node ID (token and rest nodes keep
it), but `check_position(..., allow_zero=False)` rejects it where position 0 (the attention sink) is not allowed.
"""
import datetime
import re
from typing import NamedTuple, Optional

POLES = ("pos", "neg")
_INT = r"(0|[1-9][0-9]*)"
_NEURON_RE = re.compile(rf"^L{_INT}/N{_INT}$")
_MOE_RE = re.compile(rf"^L{_INT}/E{_INT}/N{_INT}$")
_MODEL_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*@[0-9a-f]{7}$")
_REV_RE = re.compile(r"^[0-9a-f]{40}$")
_POS_RE = re.compile(rf"^{_INT}$")
_REST_RE = re.compile(rf"^rest/L{_INT}@{_INT}$")
_LABEL_RE = re.compile(r"^(?P<neuron>[^:]+):(?P<pole>pos|neg):v(?P<v>[1-9][0-9]*)$")
_CASE_RE = re.compile(r"^c(?P<n>[0-9]{6,})$")
_GRAPH_RE = re.compile(r"^(?P<case>c[0-9]{6,})\.g(?P<k>[1-9][0-9]*)$")
_GROUP_RE = re.compile(r"^grp(?P<n>[0-9]{5,})$")
_MOTIF_RE = re.compile(r"^mot(?P<n>[0-9]{4,})$")
_RUN_RE = re.compile(r"^(?P<kind>[a-z][a-z0-9_]*)-(?P<ts>[0-9]{8}T[0-9]{6})-(?P<hex>[0-9a-f]{4})$")


class IDError(ValueError):
    """An ID that does not follow the ID contracts."""


class ModelKeyMismatch(ValueError):
    """Data from two model keys must never merge."""


class Neuron(NamedTuple):
    layer: int
    index: int
    expert: Optional[int] = None

    def __str__(self):
        return format_neuron(self.layer, self.index, self.expert)


class Node(NamedTuple):
    type: str                      # "neuron" | "token" | "out" | "rest"
    layer: Optional[int] = None
    index: Optional[int] = None
    pos: Optional[int] = None
    expert: Optional[int] = None


class Label(NamedTuple):
    neuron_id: str
    pole: str
    version: int


class GraphRef(NamedTuple):
    case_id: str
    k: int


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
    """Print a neuron ID. `expert` is the reserved mixture-of-experts form; Phase 1 never passes it."""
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


def is_neuron_id(s, n_layers=None, n_neurons=None):
    try:
        parse_neuron(s, n_layers, n_neurons)
        return True
    except IDError:
        return False


def all_neuron_ids(n_layers, n_neurons):
    """Every neuron ID of a model, layer-major (sizes from model.config)."""
    return [format_neuron(layer, i) for layer in range(n_layers) for i in range(n_neurons)]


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


def require_same_model_key(*keys):
    """Raise ModelKeyMismatch unless every key is the same valid model key; return that key.

    Call it before merging heaps, catalogs, graphs or statistics from two sources."""
    if not keys:
        raise ValueError("no model keys given")
    keys = [parse_model_key(k) for k in keys]
    if len(set(keys)) != 1:
        raise ModelKeyMismatch(f"refusing to merge data across model keys: {sorted(set(keys))}")
    return keys[0]


def format_global(model_key_, neuron_id):
    """`{model_key}:{neuron_id}`, for IDs that leave one model's database (milestone 7, reports)."""
    parse_model_key(model_key_)
    parse_neuron(neuron_id)
    return f"{model_key_}:{neuron_id}"


def parse_global(s, n_layers=None, n_neurons=None):
    if not isinstance(s, str) or s.count(":") != 1:
        raise IDError(f"not a global neuron ID: {s!r}")
    key, nid = s.split(":")
    return parse_model_key(key), parse_neuron(nid, n_layers, n_neurons)


# ---- poles and positions ---------------------------------------------------------------------------------------
def check_pole(p):
    if p not in POLES:
        raise IDError(f"pole must be 'pos' or 'neg', got {p!r}")
    return p


def pole_of(activation):
    """The active pole of a firing: the sign of the neuron's own activation."""
    return "neg" if activation < 0 else "pos"


def check_position(pos, n_positions=None, allow_zero=True):
    """Absolute, zero-based position. allow_zero=False rejects position 0."""
    if not _int_ok(pos):
        raise IDError(f"position must be a non-negative int, got {pos!r}")
    if not allow_zero and pos == 0:
        raise IDError("position 0 is the attention sink: never a neuron node, ablation, steering or control site")
    if n_positions is not None and not pos < n_positions:
        raise IDError(f"position {pos} out of range (input has {n_positions} tokens)")
    return pos


def _parse_pos(s, whole):
    if not _POS_RE.match(s):
        raise IDError(f"bad position in {whole!r}")
    return int(s)


# ---- graph nodes -----------------------------------------------------------------------------------------------
def neuron_node_id(neuron_id, pos):
    parse_neuron(neuron_id)
    check_position(pos)
    return f"{neuron_id}@{pos}"


def token_node_id(pos):
    check_position(pos)
    return f"tok@{pos}"


def rest_node_id(layer, pos):
    if not _int_ok(layer):
        raise IDError(f"bad layer {layer!r}")
    check_position(pos)
    return f"rest/L{layer}@{pos}"


OUT = "out"


def parse_node(s, n_layers=None, n_neurons=None, n_positions=None):
    """Parse a graph node ID: `{neuron_id}@{pos}`, `tok@{pos}`, `out` or `rest/L{layer}@{pos}`."""
    if not isinstance(s, str):
        raise IDError(f"node ID must be a string, got {type(s).__name__}")
    if s == OUT:
        return Node("out")
    m = _REST_RE.match(s)
    if m:
        layer, pos = int(m.group(1)), int(m.group(2))
        _check_range(layer, 0, n_layers, None, s)
        check_position(pos, n_positions)
        return Node("rest", layer=layer, pos=pos)
    if s.startswith("tok@"):
        pos = _parse_pos(s[4:], s)
        check_position(pos, n_positions)
        return Node("token", pos=pos)
    if s.count("@") != 1:
        raise IDError(f"not a node ID: {s!r}")
    nid, p = s.split("@")
    n = parse_neuron(nid, n_layers, n_neurons)
    pos = _parse_pos(p, s)
    check_position(pos, n_positions)
    return Node("neuron", layer=n.layer, index=n.index, pos=pos, expert=n.expert)


def format_node(node):
    if node.type == "out":
        return OUT
    if node.type == "token":
        return token_node_id(node.pos)
    if node.type == "rest":
        return rest_node_id(node.layer, node.pos)
    if node.type == "neuron":
        return neuron_node_id(format_neuron(node.layer, node.index, node.expert), node.pos)
    raise IDError(f"unknown node type {node.type!r}")


# ---- labels, cases, graphs, groups, motifs, runs ---------------------------------------------------------------
def format_label(neuron_id, pole, version):
    parse_neuron(neuron_id)
    check_pole(pole)
    if not _int_ok(version) or version < 1:
        raise IDError(f"label version must be an int >= 1, got {version!r}")
    return f"{neuron_id}:{pole}:v{version}"


def parse_label(s):
    m = _LABEL_RE.match(s) if isinstance(s, str) else None
    if not m:
        raise IDError(f"not a label ID: {s!r} (want {{neuron_id}}:{{pole}}:v{{version}})")
    parse_neuron(m.group("neuron"))
    return Label(m.group("neuron"), m.group("pole"), int(m.group("v")))


def format_case(n):
    if not _int_ok(n):
        raise IDError(f"case number must be a non-negative int, got {n!r}")
    return f"c{n:06d}"


def parse_case(s):
    m = _CASE_RE.match(s) if isinstance(s, str) else None
    if not m or format_case(int(m.group("n"))) != s:
        raise IDError(f"not a case ID: {s!r} (want c{{n:06d}})")
    return int(m.group("n"))


def format_graph(case_id, k):
    parse_case(case_id)
    if not _int_ok(k) or k < 1:
        raise IDError(f"graph number must be an int >= 1, got {k!r}")
    return f"{case_id}.g{k}"


def parse_graph(s):
    m = _GRAPH_RE.match(s) if isinstance(s, str) else None
    if not m:
        raise IDError(f"not a graph ID: {s!r} (want {{case_id}}.g{{k}})")
    parse_case(m.group("case"))
    return GraphRef(m.group("case"), int(m.group("k")))


def _fmt_counter(prefix, width, n):
    if not _int_ok(n):
        raise IDError(f"{prefix} number must be a non-negative int, got {n!r}")
    return f"{prefix}{n:0{width}d}"


def format_group(n):
    return _fmt_counter("grp", 5, n)


def parse_group(s):
    m = _GROUP_RE.match(s) if isinstance(s, str) else None
    if not m or format_group(int(m.group("n"))) != s:
        raise IDError(f"not a group ID: {s!r} (want grp{{n:05d}})")
    return int(m.group("n"))


def format_motif(n):
    return _fmt_counter("mot", 4, n)


def parse_motif(s):
    m = _MOTIF_RE.match(s) if isinstance(s, str) else None
    if not m or format_motif(int(m.group("n"))) != s:
        raise IDError(f"not a motif ID: {s!r} (want mot{{n:04d}})")
    return int(m.group("n"))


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
