"""NeuronHooks: record, ablate, steer, head ablation and attribution on every Qwen3 MLP neuron.

Host file: imports only torch and its siblings by bare name, does no work at import time.

A neuron is one channel of the MLP hidden vector fed into `down_proj`. Per layer the hooks see the gate
(`gate_proj` output), the value (`up_proj` output) and the activation (`down_proj` input), shape [batch, T, I].

Modes (all context managers; they nest and compose, and an ablation of a clamped site wins):

    record(layers=None, device="cpu", qk=False, rms=False) -> Recording  changes nothing
    ablate(sites, baseline="zero", condition="always", freeze_attention_from=None)
    steer(sites, mode="set"|"add", value, scope="prompt"|"generated"|"all"|"from_last_prompt")
    steer_rows(sites, mode, values [batch, n_sites], scope)  each batch row its own values; NaN = untouched
    steer_dense_rows(vectors {layer: [I]}, rows [batch, n_layers] or None, scope)  additive: add a whole-layer
        vector to every neuron of a layer, per batch row on or off (the all-neuron ceiling check)
    ablate_heads([(layer, head, query_positions or None), ...])
    attribution(rule="relp"|"gxa"|"edge", baseline="zero") -> Leaves

Further helpers: `intervention(iv)` applies a case's clamp; `hold(rec)` holds attention patterns
and 1/rms at a recording's values for the edge rescale test; `ablate_rows(rows, positions)` gives each
batch row its own ablated neuron, for the single-neuron scan. Residual stream: `record_resid(layers)` keeps
each decoder layer's output (the residual stream after that layer) from the forward that starts at position 0;
`patch_resid_rows(layers, vectors)` replaces, per batch row, the residual stream after one layer at the row's last
prompt positions, in that forward only (the prefill under `generate()`; later tokens see it through the cache).

Rules every mode follows:

1. Positions are absolute, zero-based token indices of the full input. Under `generate()` with the KV cache the
   hooks map each chunk's offsets to absolute positions with the cache length (`past_key_values.get_seq_length()` at
   the start of the forward). transformers 5.22.1 no longer passes `cache_position`, so this replaces it.
   `positions=None` means every position >= 1: position 0 is never ablated or steered, and a Site that names position 0 is refused. Baselines are always passed in; this module never
   reads a database.
2. Attribution needs frozen parameters and a live graph: entering `attribution` raises if any parameter requires
   grad, if gradients are disabled or if inference mode is on. Gradients come from zero leaves
   delta = zeros_like(a, requires_grad=True) added to each down_proj input (a + delta) and to the token embeddings,
   never from `a.detach().requires_grad_()` copies, which drop every path through later MLPs.
3. `edge` feeds every down_proj input in as detach(a) + delta, so gradients follow only paths through no MLP.
4. Order inside each down_proj pre-hook: RelP's forward-equal recomputation, then steering edits in the order their
   contexts were entered, then dense adds, then ablations (so an ablation of a clamped site wins),
   then the edge detach, then the zero leaf, then recording. Every context undoes itself on exit.

RelP backward rules, each forward-exact:
  every RMSNorm (input, post-attention, q_norm, k_norm, final) uses detach(1/rms(x));
  q and k are detached where q_norm and k_norm return them, so the attention probabilities get no gradient
  (RoPE is a fixed linear map, so this equals detaching them at SDPA's input);
  SiLU(g) passes gradient as if it were g * detach(sigmoid(g)), and the product SiLU(g) * v uses the half rule:
  1/2 v grad to SiLU(g) and 1/2 SiLU(g) grad to v. Together: d/dg = 1/2 sigmoid(g) v grad, d/dv = 1/2 SiLU(g) grad.
`edge` uses the first two rules and the MLP stop-gradient; `gxa` is plain autograd.

Recording q and k (`qk=True`) keeps the outputs of q_norm and k_norm, shape [batch, T, heads, head_dim]: the q and
k just before RoPE. RoPE is a fixed function of the absolute position, so `ablate(..., freeze_attention_from=rec)`
substitutes them there and the attention probabilities equal the recording's.
"""
import collections
import contextlib
import dataclasses
from typing import Mapping, Optional

import torch
import torch.nn.functional as F

if __package__:
    from . import nm_ids
else:
    import nm_ids

RULES = ("relp", "gxa", "edge")
MODES = ("set", "add")
SCOPES = ("prompt", "generated", "all", "from_last_prompt")


# ---- sites and baselines ---------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Site:
    """One neuron and the absolute positions an edit applies at; positions=None means every position >= 1."""
    layer: int
    index: int
    positions: Optional[tuple] = None

    def __post_init__(self):
        for v in (self.layer, self.index):
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"Site layer and index must be non-negative ints, got {self.layer!r}, {self.index!r}")
        if self.positions is not None:
            pos = tuple(sorted(set(int(p) for p in self.positions)))
            for p in pos:
                nm_ids.check_position(p, allow_zero=False)
            object.__setattr__(self, "positions", pos)

    @property
    def neuron_id(self):
        return nm_ids.format_neuron(self.layer, self.index)


def site(neuron_id, positions=None):
    n = nm_ids.parse_neuron(neuron_id, allow_moe=False)
    return Site(n.layer, n.index, None if positions is None else tuple(positions))


def sites_from_json(items):
    """Sites from JSON: each {"neuron_id": "L3/N7", "positions": [..] | null} or {"layer", "index", "positions"}."""
    out = []
    for it in items:
        if "neuron_id" in it:
            out.append(site(it["neuron_id"], it.get("positions")))
        else:
            out.append(Site(int(it["layer"]), int(it["index"]),
                            None if it.get("positions") is None else tuple(it["positions"])))
    return out


def sites_to_json(sites):
    return [{"neuron_id": s.neuron_id, "positions": None if s.positions is None else list(s.positions)}
            for s in sites]


class Baseline:
    """'zero' or a Mapping neuron_id -> value (e.g. corpus means). Strict: a needed neuron missing is an error."""

    def __init__(self, baseline, n_layers, n_neurons):
        self.zero = isinstance(baseline, str)
        if self.zero and baseline != "zero":
            raise ValueError(f"baseline must be 'zero' or a mapping neuron_id -> value, got {baseline!r}")
        self.n_layers, self.n_neurons = n_layers, n_neurons
        self._by_layer = {}
        if not self.zero:
            if not isinstance(baseline, Mapping):
                raise ValueError("baseline must be 'zero' or a mapping neuron_id -> value")
            for nid, val in baseline.items():
                n = nm_ids.parse_neuron(nid, n_layers, n_neurons, allow_moe=False)
                self._by_layer.setdefault(n.layer, {})[n.index] = float(val)
        self._vec = {}

    @property
    def name(self):
        return "zero" if self.zero else "mean"

    def values(self, layer, indices):
        """Baseline values for `indices` at `layer`, as a float32 tensor."""
        if self.zero:
            return torch.zeros(len(indices))
        row = self._by_layer.get(layer, {})
        missing = [i for i in indices if i not in row]
        if missing:
            raise KeyError(f"baseline has no value for {len(missing)} neuron(s) at layer {layer}, "
                           f"e.g. {nm_ids.format_neuron(layer, missing[0])}")
        return torch.tensor([row[i] for i in indices], dtype=torch.float32)

    def vector(self, layer):
        """The whole layer's baseline, float32 [I]; for a mapping every neuron of the layer must be present."""
        if layer not in self._vec:
            self._vec[layer] = self.values(layer, list(range(self.n_neurons)))
        return self._vec[layer]


# ---- what the contexts return ----------------------------------------------------------------------------------
class Recording:
    """Gate, value and activation per layer (and q, k with qk=True), [batch, T, ...], in the model dtype.

    Each forward that starts at position 0 opens a new segment; a `generate()` call is one segment made of its
    prefill and one chunk per step, joined by absolute position. Accessors need `seg` when there is more than one."""

    def __init__(self, layers, device, qk=False, rms=False, columns=None, names=None):
        self.layers, self.device, self.qk, self.rms = layers, device, qk, rms
        self.columns = None if columns is None else {int(L): [int(i) for i in c] for L, c in columns.items()}
        self.names = None if names is None else frozenset(names)
        self._cols = {}
        self._segs = []

    def _start(self):
        self._segs.append({})

    def _add(self, name, layer, offset, t):
        if self.names is not None and name in ("gate", "value", "act") and name not in self.names:
            return                                     # not asked for: not copied at all
        t = t.detach()
        if self.columns is not None and name in ("gate", "value", "act") and layer in self.columns:
            # keep only the asked neurons, sliced where the tensor lives, before any copy to ``device``
            ix = self._cols.get((layer, t.device))
            if ix is None:
                ix = self._cols[(layer, t.device)] = torch.tensor(self.columns[layer], dtype=torch.long, device=t.device)
            t = t.index_select(-1, ix)
        if not self._segs:
            self._start()
        self._segs[-1].setdefault(name, {}).setdefault(layer, []).append((offset, t.to(self.device, copy=True)))

    @property
    def n_segments(self):
        return len(self._segs)

    def _get(self, name, layer, seg=None):
        if seg is None:
            if len(self._segs) != 1:
                raise ValueError(f"recording has {len(self._segs)} segments; pass seg=")
            seg = 0
        try:
            chunks = self._segs[seg][name][layer]
        except KeyError:
            raise KeyError(f"nothing recorded for {name!r} at layer {layer}") from None
        pos = 0
        for off, t in chunks:
            if off != pos:
                raise ValueError(f"recorded chunks of {name!r} at layer {layer} are not contiguous at {off}")
            pos += t.shape[1]
        return chunks[0][1] if len(chunks) == 1 else torch.cat([t for _, t in chunks], 1)

    def gate(self, layer, seg=None):
        return self._get("gate", layer, seg)

    def value(self, layer, seg=None):
        return self._get("value", layer, seg)

    def act(self, layer, seg=None):
        return self._get("act", layer, seg)

    def q(self, layer, seg=None):
        return self._get("q", layer, seg)

    def k(self, layer, seg=None):
        return self._get("k", layer, seg)

    def inv_rms(self, name, layer, seg=None):
        """1/rms of norm `name` (rms_in, rms_post, rms_q, rms_k; rms_final with layer -1), float32."""
        return self._get(name, layer, seg)

    def n_positions(self, seg=None):
        return self.act(self.layers[0], seg).shape[1]


class Leaves:
    """Zero leaves of one attribution forward. grad(l) = dy/da at layer l; score(l) = (a - b) * dy/da (float32)."""

    def __init__(self, rule, baseline):
        self.rule, self.baseline = rule, baseline
        self._delta, self._act, self._gate, self._value = {}, {}, {}, {}
        self.embed_delta = None
        self.embed_x = None

    def _set(self, layer, a, delta, g, v):
        self._delta[layer], self._act[layer], self._gate[layer], self._value[layer] = delta, a, g, v

    @property
    def layers(self):
        return sorted(self._delta)

    def leaf(self, layer):
        return self._delta[layer]

    def inputs(self, layers=None, embed=True):
        """Leaf tensors for torch.autograd.grad: the chosen layers' deltas, then the embedding delta."""
        ls = self.layers if layers is None else list(layers)
        out = [self._delta[layer] for layer in ls]
        if embed and self.embed_delta is not None:
            out.append(self.embed_delta)
        return out

    def act(self, layer):
        return self._act[layer]

    def gate(self, layer):
        """The live gate pre-activation (in the autograd graph): a target for edge backward passes."""
        return self._gate[layer]

    def value(self, layer):
        return self._value[layer]

    def grad(self, layer):
        g = self._delta[layer].grad
        if g is None:
            raise RuntimeError(f"no gradient at layer {layer}: call backward() on the metric first")
        return g

    def score(self, layer, grad=None):
        grad = self.grad(layer) if grad is None else grad
        a = self._act[layer].float()
        if not self.baseline.zero:
            a = a - self.baseline.vector(layer).to(a.device)
        return a * grad.float()

    def grad_embed(self):
        if self.embed_delta is None or self.embed_delta.grad is None:
            raise RuntimeError("no embedding gradient: call backward() first")
        return self.embed_delta.grad

    def score_embed(self, grad=None):
        """Token-node scores x . dy/dx over the hidden dimension, float32 [batch, T]."""
        grad = self.grad_embed() if grad is None else grad
        return (self.embed_x.float() * grad.float()).sum(-1)


class _SiLUProduct(torch.autograd.Function):
    """a = SiLU(g) * v, forward-exact, with a chosen backward.

    identity=True passes gradient through SiLU as if it were g * detach(sigmoid(g)); half=True splits the product's
    gradient 1/2 v grad to SiLU(g) and 1/2 SiLU(g) grad to v. RelP uses both."""

    @staticmethod
    def forward(ctx, g, v, identity, half):
        ctx.save_for_backward(g, v)
        ctx.identity, ctx.half = identity, half
        return F.silu(g) * v

    @staticmethod
    def backward(ctx, grad):
        g, v = ctx.saved_tensors
        gf, vf, grf = g.float(), v.float(), grad.float()
        sg = torch.sigmoid(gf)
        ds = sg if ctx.identity else sg * (1 + gf * (1 - sg))
        h = 0.5 if ctx.half else 1.0
        return (h * ds * vf * grf).to(g.dtype), (h * F.silu(gf) * grf).to(v.dtype), None, None


def relp_product(g, v, identity=True, half=True):
    return _SiLUProduct.apply(g, v, identity, half)


RELP_PARTS = frozenset({"norm", "qk", "silu", "half"})     # the four RelP changes
EDGE_PARTS = frozenset({"norm", "qk"})                     # rule E keeps changes 1 and 2 (plus the MLP detach)


# ---- edits -----------------------------------------------------------------------------------------------------
class _Edit:
    kind = None


class _Record(_Edit):
    kind = "record"

    def __init__(self, rec, layers):
        self.rec, self.layers = rec, set(layers)


class _SiteEdit(_Edit):
    """Steering or ablation sites grouped per layer and position spec, as index tensors."""

    def __init__(self, kind, sites, values, n_layers, n_neurons, baseline=None):
        """`values` per site (steering), or None to take each group's values from `baseline` (ablation)."""
        self.kind = kind
        self.groups = {}                     # layer -> list of (positions or None, idx LongTensor, values float32)
        tmp = {}
        for j, s in enumerate(sites):
            if s.layer >= n_layers or s.index >= n_neurons:
                raise ValueError(f"site {s.neuron_id} out of range ({n_layers} layers x {n_neurons} neurons)")
            tmp.setdefault((s.layer, s.positions), {})[s.index] = None if values is None else float(values[j])
        for (layer, pos), d in tmp.items():
            idx = sorted(d)
            val = baseline.values(layer, idx) if values is None else torch.tensor([d[i] for i in idx],
                                                                                 dtype=torch.float32)
            self.groups.setdefault(layer, []).append((pos, torch.tensor(idx, dtype=torch.long), val))


class _Steer(_SiteEdit):
    def __init__(self, sites, mode, values, scope, n_layers, n_neurons):
        super().__init__("steer", sites, values, n_layers, n_neurons)
        self.mode, self.scope = mode, scope


class _RowSteer(_Edit):
    """Steering where each batch row has its own value per site (one push per question): ``values`` [B, n_sites];
    NaN leaves that row's neuron untouched (as 0 in "add" mode). Every site acts at every position of the scope."""
    kind = "steer"

    def __init__(self, sites, mode, values, scope, n_layers, n_neurons):
        self.mode, self.scope = mode, scope
        v = torch.as_tensor(values, dtype=torch.float32, device="cpu")     # moved to the model's device in the hook
        if v.dim() != 2 or v.shape[1] != len(sites):
            raise ValueError(f"steer_rows needs values [batch, {len(sites)}], got {tuple(v.shape)}")
        if mode == "add":
            v = torch.nan_to_num(v, nan=0.0)
        self.groups = {}
        per = {}
        for j, s in enumerate(sites):
            if s.layer >= n_layers or s.index >= n_neurons:
                raise ValueError(f"site {s.neuron_id} out of range ({n_layers} layers x {n_neurons} neurons)")
            if s.positions is not None:
                raise ValueError("steer_rows sites act on the whole scope (positions must be None)")
            if s.index in per.setdefault(s.layer, {}):
                raise ValueError(f"site {s.neuron_id} given twice")
            per[s.layer][s.index] = j
        for layer, d in per.items():
            idx = sorted(d)
            self.groups[layer] = [(None, torch.tensor(idx, dtype=torch.long, device="cpu"), v[:, [d[i] for i in idx]].contiguous())]


class _DenseRows(_Edit):
    """Add ``vectors[layer]`` ([n_neurons]) to every neuron of that layer, for the batch rows whose ``rows[r, layer]``
    is on (``rows`` None: every row). The vectors are copied to the model's device once, not at every forward."""
    kind = "dense"

    def __init__(self, vectors, rows, scope, n_layers, n_neurons):
        self.scope = scope
        self.vec, self._dev = {}, {}
        for L, v in vectors.items():
            L = int(L)
            if not 0 <= L < n_layers:
                raise ValueError(f"layer {L} out of range ({n_layers} layers)")
            t = torch.as_tensor(v, dtype=torch.float32, device="cpu").detach().reshape(-1)
            if t.numel() != n_neurons:
                raise ValueError(f"layer {L}: a dense vector needs {n_neurons} values, got {t.numel()}")
            self.vec[L] = t
        self.rows = None
        if rows is not None:
            r = torch.as_tensor(rows, dtype=torch.float32, device="cpu").detach()
            if r.dim() != 2 or r.shape[1] != n_layers:
                raise ValueError(f"steer_dense_rows needs rows [batch, {n_layers}], got {tuple(r.shape)}")
            self.rows = r

    def on_device(self, layer, device, dtype):
        """(vector [I], row mask [B] or None) for ``layer`` on ``device``; cached per (layer, device, dtype)."""
        k = (int(layer), str(device), dtype)
        if k not in self._dev:
            m = None if self.rows is None else self.rows[:, int(layer)].to(device=device, dtype=dtype)
            self._dev[k] = (self.vec[int(layer)].to(device=device, dtype=dtype), m)
        return self._dev[k]


class _Ablate(_SiteEdit):
    def __init__(self, sites, baseline, condition, freeze, n_layers, n_neurons):
        super().__init__("ablate", sites, None, n_layers, n_neurons, baseline)
        self.cond, self.thr = _parse_condition(condition)
        self.freeze = freeze


class _RowAblate(_Edit):
    """Per batch row r, ablate neuron rows[r] at the given absolute positions (the single-neuron scan)."""
    kind = "rows"

    def __init__(self, rows, positions, baseline):
        self.positions = tuple(positions)
        self.groups = {}
        per = {}
        for r, (layer, index) in enumerate(rows):
            if index is None:
                continue
            per.setdefault(layer, []).append((r, index))
        for layer, items in per.items():
            r = torch.tensor([x[0] for x in items], dtype=torch.long)
            i = torch.tensor([x[1] for x in items], dtype=torch.long)
            self.groups[layer] = (r, i, baseline.values(layer, [x[1] for x in items]))


class _Heads(_Edit):
    kind = "heads"

    def __init__(self, heads, n_layers, n_heads):
        self.groups = {}
        for layer, head, pos in heads:
            if not 0 <= layer < n_layers or not 0 <= head < n_heads:
                raise ValueError(f"head ({layer}, {head}) out of range ({n_layers} layers x {n_heads} heads)")
            if pos is not None:
                pos = tuple(sorted(set(int(p) for p in pos)))
                for p in pos:
                    nm_ids.check_position(p, allow_zero=False)
            self.groups.setdefault(layer, []).append((head, pos))


class _ResidRecord(_Edit):
    """The output of each listed decoder layer, [batch, T, hidden] float32 on ``device``, from the forward that
    starts at position 0 (a later forward under the cache is not kept)."""
    kind = "resid_record"

    def __init__(self, layers, device):
        self.layers, self.device, self.out = set(layers), device, {}

    def get(self, layer):
        return self.out[int(layer)]


class _ResidPatch(_Edit):
    """Batch row r gets the output of decoder layer ``layers[r]`` replaced at its last ``len(vectors[r])``
    positions by ``vectors[r]`` ([n_r, hidden], or [hidden] for the last prompt token alone). A negative layer (or None)
    leaves the row untouched. Prompts are left-padded, so a row's last prompt token is the forward's last column in
    the forward that starts at position 0; only that forward is edited, and position 0 never is (it is the attention sink)."""
    kind = "resid_patch"

    def __init__(self, layers, vectors, n_layers):
        if len(layers) != len(vectors):
            raise ValueError(f"patch_resid_rows: {len(layers)} layers for {len(vectors)} rows")
        self.n_rows = len(layers)
        self.by_layer = {}
        for r, (L, v) in enumerate(zip(layers, vectors)):
            if L is None or int(L) < 0:
                continue
            if int(L) >= n_layers:
                raise ValueError(f"layer {L} out of range ({n_layers} layers)")
            t = torch.as_tensor(v, dtype=torch.float32, device=v.device if torch.is_tensor(v) else "cpu")   # moved in the hook
            if t.dim() == 1:
                t = t[None, :]
            if t.dim() != 2 or t.shape[0] < 1:
                raise ValueError(f"patch_resid_rows: row {r} needs [n, hidden], got {tuple(t.shape)}")
            self.by_layer.setdefault(int(L), []).append((r, t))


class _Hold(_Edit):
    kind = "hold"

    def __init__(self, rec, attention, norms):
        self.rec, self.attention, self.norms = rec, attention, norms


class _Attr(_Edit):
    kind = "attr"

    def __init__(self, rule, leaves, parts):
        self.rule, self.leaves, self.parts = rule, leaves, parts


def _parse_condition(c):
    if c == "always":
        return "always", None
    if c == "gate_closed":
        return "gate_closed", None
    if c in ("act_pos", "act_nonpos"):
        return c, None
    if isinstance(c, str) and c.startswith("gate_above:"):
        return "gate_above", float(c.split(":", 1)[1])
    raise ValueError(f"condition must be 'always', 'gate_closed', 'gate_above:<x>', 'act_pos' or 'act_nonpos', got {c!r}")


# ---- the hook module -------------------------------------------------------------------------------------------
class NeuronHooks:
    """Hooks on `model.model.layers[i].mlp` and the attention modules of one Qwen3 model."""

    def __init__(self, model, model_key):
        self.model = model
        self.model_key = nm_ids.parse_model_key(model_key)
        self.base = model.model
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        self.n_layers, self.n_neurons = int(cfg.num_hidden_layers), int(cfg.intermediate_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        self._active = []
        self._handles = []
        self._offset = 0
        self._len = 0
        self._prompt_len = None
        self._cur = {}
        self.chunks = collections.deque(maxlen=4096)   # (offset, length) of recent forwards seen under a context

    # -- public modes -------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def record(self, layers=None, device="cpu", qk=False, rms=False, columns=None, names=None, into=None):
        """Capture gate, value and activation; with qk=True also q and k (before RoPE), with rms=True also every
        RMSNorm's 1/rms factor (names rms_in, rms_post, rms_q, rms_k per layer and rms_final at layer -1).
        Additive (NM scan on 32B): ``columns`` {layer: [neuron index, ...]} keeps only those neurons of gate, value
        and activation, in that order (duplicates allowed), sliced on the tensor's own device before any copy;
        ``names`` (a subset of "gate", "value", "act") skips the others. Values are the same numbers as a full
        recording's columns; without both arguments nothing changes. Additive: ``into`` is a Recording (or a
        subclass that overrides ``_add``, e.g. to keep only a reduction of each activation) to fill instead of a new one."""
        layers = list(range(self.n_layers)) if layers is None else sorted(set(int(x) for x in layers))
        for x in layers:
            if not 0 <= x < self.n_layers:
                raise ValueError(f"layer {x} out of range")
        rec = into if into is not None else Recording(layers, device, qk, rms, columns, names)
        with self._entered(_Record(rec, layers)):
            yield rec

    @contextlib.contextmanager
    def hold(self, rec, attention=True, norms=True):
        """Hold attention patterns (q, k) and RMSNorm 1/rms factors at a recording's values (a helper
        for the edge rescale test): with both held and MLP stop-gradients, a target's pre-activations are exactly linear in
        each source, so the edge rescale test can rescale a source in the forward pass."""
        if attention and not rec.qk:
            raise ValueError("hold(attention=True) needs a Recording made with record(qk=True)")
        if norms and not rec.rms:
            raise ValueError("hold(norms=True) needs a Recording made with record(rms=True)")
        with self._entered(_Hold(rec, attention, norms)):
            yield

    @contextlib.contextmanager
    def ablate(self, sites, baseline="zero", condition="always", freeze_attention_from=None):
        sites = list(sites)
        if freeze_attention_from is not None and not getattr(freeze_attention_from, "qk", False):
            raise ValueError("freeze_attention_from needs a Recording made with record(qk=True)")
        e = _Ablate(sites, self._baseline(baseline), condition, freeze_attention_from, self.n_layers,
                    self.n_neurons)
        with self._entered(e):
            yield

    @contextlib.contextmanager
    def steer(self, sites, mode, value, scope="all"):
        sites = list(sites)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
        if isinstance(value, Mapping):
            values = [float(value[s]) for s in sites]
        else:
            values = [float(value)] * len(sites)
        with self._entered(_Steer(sites, mode, values, scope, self.n_layers, self.n_neurons)):
            yield

    @contextlib.contextmanager
    def steer_rows(self, sites, mode, values, scope="all"):
        """Like ``steer``, but ``values`` is [batch rows, n_sites], one row of values per batch row (the
        forward's batch must have exactly that many rows). NaN leaves that row's neuron untouched in either mode."""
        sites = list(sites)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
        with self._entered(_RowSteer(sites, mode, values, scope, self.n_layers, self.n_neurons)):
            yield

    @contextlib.contextmanager
    def steer_dense_rows(self, vectors, rows=None, scope="all"):
        """Additive: add ``vectors[layer]`` (a [n_neurons] vector) to every neuron of each listed layer at every
        position of ``scope``. ``rows`` ([batch rows, n_layers] of 0/1, or None for every row) turns the add on or off
        per batch row and layer; the forward's batch must then have exactly that many rows. Composes with ``steer`` and
        ``steer_rows``: dense adds run after the site steering edits and before ablations."""
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
        with self._entered(_DenseRows(vectors, rows, scope, self.n_layers, self.n_neurons)):
            yield

    @contextlib.contextmanager
    def record_resid(self, layers=None, device="cpu"):
        """Keep each listed decoder layer's output (the residual stream after it) from the forward that
        starts at position 0, as float32 on ``device``; read it with ``.get(layer)`` -> [batch, T, hidden]. A patch in
        the same forward is recorded as patched. Changes nothing."""
        layers = list(range(self.n_layers)) if layers is None else sorted(set(int(x) for x in layers))
        for x in layers:
            if not 0 <= x < self.n_layers:
                raise ValueError(f"layer {x} out of range")
        e = _ResidRecord(layers, device)
        with self._entered(e):
            yield e

    @contextlib.contextmanager
    def patch_resid_rows(self, layers, vectors):
        """Per batch row r, replace the residual stream after decoder layer ``layers[r]`` at the row's
        last ``len(vectors[r])`` positions with ``vectors[r]`` ([n, hidden] or [hidden]), in the forward that starts at
        position 0 only (the prompt). A negative layer leaves that row untouched. The forward's batch must have exactly
        ``len(layers)`` rows, and no row may reach position 0."""
        with self._entered(_ResidPatch(list(layers), list(vectors), self.n_layers)):
            yield

    @contextlib.contextmanager
    def ablate_heads(self, heads):
        with self._entered(_Heads(list(heads), self.n_layers, self.n_heads)):
            yield

    @contextlib.contextmanager
    def attribution(self, rule="relp", baseline="zero", _parts=None):
        """`_parts` (tests and negative controls only, never in a graph) replaces the rule's set of backward changes
        by a subset of RELP_PARTS. E.g. rule "relp" with {"norm", "qk"} freezes attention and norms but lets
        gradients run through the MLPs unchanged: the rule that fails."""
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
        defaults = {"relp": RELP_PARTS, "edge": EDGE_PARTS, "gxa": frozenset()}
        parts = defaults[rule] if _parts is None else frozenset(_parts)
        if not parts <= RELP_PARTS:
            raise ValueError(f"unknown backward parts {sorted(parts - RELP_PARTS)}")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("attribution cannot run in inference mode (the zero leaves need an autograd graph)")
        if not torch.is_grad_enabled():
            raise RuntimeError("attribution needs gradients enabled: do not run it under torch.no_grad (the zero leaves need an autograd graph)")
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("attribution needs frozen parameters (requires_grad=False); use nm_model.freeze")
        if any(e.kind == "attr" for e in self._active):
            raise RuntimeError("one attribution context at a time")
        leaves = Leaves(rule, self._baseline(baseline))
        with self._entered(_Attr(rule, leaves, parts)):
            yield leaves

    @contextlib.contextmanager
    def ablate_rows(self, rows, positions, baseline="zero"):
        """Scan helper: batch row r ablates neuron rows[r] = (layer, index) at `positions`; (layer, None) = clean."""
        for p in positions:
            nm_ids.check_position(p, allow_zero=False)
        with self._entered(_RowAblate(rows, positions, self._baseline(baseline))):
            yield

    def intervention(self, iv):
        """Context for a case's `intervention` ({sites, mode, value, scope}) or a null one."""
        if not iv:
            return contextlib.nullcontext()
        sites = sites_from_json(iv["sites"])
        value = iv["value"]
        if isinstance(value, list):
            value = {s: float(v) for s, v in zip(sites, value)}
        return self.steer(sites, iv.get("mode", "set"), value, iv.get("scope", "all"))

    # -- plumbing -----------------------------------------------------------------------------------------------
    def _baseline(self, b):
        return b if isinstance(b, Baseline) else Baseline(b, self.n_layers, self.n_neurons)

    @contextlib.contextmanager
    def _entered(self, edit):
        if not self._active:
            self._install()
        self._active.append(edit)
        try:
            yield
        finally:
            self._active.remove(edit)
            if not self._active:
                self._uninstall()

    def _install(self):
        h = self._handles
        h.append(self.base.register_forward_pre_hook(self._pre_model, with_kwargs=True))
        h.append(self.base.embed_tokens.register_forward_hook(self._embed_hook))
        h.append(self.base.norm.register_forward_hook(self._norm_hook("rms_final", -1)))
        for i, layer in enumerate(self.base.layers):
            h.append(layer.register_forward_hook(self._resid_hook(i)))
            mlp, at = layer.mlp, layer.self_attn
            h.append(layer.input_layernorm.register_forward_hook(self._norm_hook("rms_in", i)))
            h.append(layer.post_attention_layernorm.register_forward_hook(self._norm_hook("rms_post", i)))
            if hasattr(at, "q_norm"):
                h.append(at.q_norm.register_forward_hook(self._norm_hook("rms_q", i)))
                h.append(at.k_norm.register_forward_hook(self._norm_hook("rms_k", i)))
            # q and k as they leave q_norm and k_norm (Qwen3), or q_proj and k_proj where a model has no q/k norm
            # (as in Llama); either way before RoPE, which is fixed by position.
            q_mod = at.q_norm if hasattr(at, "q_norm") else at.q_proj
            k_mod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
            h.append(q_mod.register_forward_hook(self._qk_hook(i, "q")))
            h.append(k_mod.register_forward_hook(self._qk_hook(i, "k")))
            h.append(at.o_proj.register_forward_pre_hook(self._heads_hook(i)))
            h.append(mlp.gate_proj.register_forward_hook(self._keep_hook(i, "g")))
            h.append(mlp.up_proj.register_forward_hook(self._keep_hook(i, "v")))
            h.append(mlp.down_proj.register_forward_pre_hook(self._act_hook(i)))

    def _uninstall(self):
        for x in self._handles:
            x.remove()
        self._handles.clear()
        self._cur = {}
        self._prompt_len = None

    def _set_prompt_len(self, n):
        """For a forward that continues a cached prefix (the scan): positions < n count as prompt positions."""
        self._prompt_len = int(n)

    def _of(self, kind):
        return [e for e in self._active if e.kind == kind]

    def _attr(self):
        a = self._of("attr")
        return a[0] if a else None

    def _local(self, positions, scope="all"):
        """Local indices in the current chunk for absolute `positions` (None = every position >= 1)."""
        off, n = self._offset, self._len
        if positions is None:
            js = [j for j in range(n) if off + j >= 1]
        else:
            js = [p - off for p in positions if off <= p < off + n]
        if scope == "prompt":
            js = [j for j in js if off + j < self._prompt_len]
        elif scope == "generated":
            js = [j for j in js if off + j >= self._prompt_len]
        elif scope == "from_last_prompt":     # the last prompt token and every position after it
            js = [j for j in js if off + j >= self._prompt_len - 1]
        return js

    def _pre_model(self, mod, args, kwargs):
        x = kwargs.get("input_ids")
        if x is None:
            x = kwargs.get("inputs_embeds")
        if x is None and args:
            x = args[0]
        pkv = kwargs.get("past_key_values")
        off = int(pkv.get_seq_length()) if pkv is not None else 0
        self._offset, self._len = off, int(x.shape[1])
        if off == 0:
            self._prompt_len = self._len
            for e in self._of("record"):
                e.rec._start()
        elif self._prompt_len is None:
            self._prompt_len = off
        self._cur = {}
        self.chunks.append((off, self._len))
        return None

    def _embed_hook(self, mod, inp, out):
        a = self._attr()
        if a is None:
            return None
        d = torch.zeros_like(out, requires_grad=True)
        a.leaves.embed_x, a.leaves.embed_delta = out.detach(), d
        return out + d

    def _norm_hook(self, name, layer):
        """RMSNorm hook: hold 1/rms at a recording's values, or detach it (RelP and edge rules), or record it.

        The recomputation repeats Qwen3RMSNorm.forward op for op (float32 inside, cast back), so values are equal."""
        def hook(mod, inp, out):
            held = [e.rec for e in self._of("hold") if e.norms]
            a = self._attr()
            recs = [e for e in self._of("record") if e.rec.rms and (layer in e.layers or layer < 0)]
            if not held and not recs and (a is None or "norm" not in a.parts):
                return None
            x = inp[0]
            dt = x.dtype
            h = x.to(torch.float32)
            if held:
                o, n = self._offset, self._len
                r = held[-1]._get(name, layer)[:, o:o + n].to(h.device)
            else:
                r = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + mod.variance_epsilon)
            for e in recs:
                e.rec._add(name, layer, self._offset, r)
            if not held and (a is None or "norm" not in a.parts):
                return None
            return mod.weight * (h * r.detach()).to(dt)
        return hook

    def _qk_hook(self, layer, which):
        def hook(mod, inp, out):
            new = None
            fr = [e.freeze for e in self._of("ablate") if e.freeze is not None] + \
                 [e.rec for e in self._of("hold") if e.attention]
            if fr:
                src = fr[-1]._get(which, layer)
                o, n = self._offset, self._len
                if src.shape[1] < o + n or src.shape[0] != out.shape[0] or src.shape[2:] != out.shape[2:]:
                    raise ValueError(f"frozen {which} at layer {layer} does not cover this input")
                new = src[:, o:o + n].to(device=out.device, dtype=out.dtype)
            else:
                a = self._attr()
                if a is not None and "qk" in a.parts:
                    new = out.detach()
            for e in self._of("record"):
                if e.rec.qk and layer in e.layers:
                    e.rec._add(which, layer, self._offset, out if new is None else new)
            return new
        return hook

    def _heads_hook(self, layer):
        def hook(mod, args):
            groups = [g for e in self._of("heads") for g in e.groups.get(layer, [])]
            if not groups:
                return None
            x = args[0].clone()
            hd = self.head_dim
            for head, pos in groups:
                js = self._local(pos)
                if js:
                    x[:, js, head * hd:(head + 1) * hd] = 0
            return (x,)
        return hook

    def _resid_hook(self, layer):
        """Decoder layer output: the residual patch (prompt forward only), then the residual recording."""
        def hook(mod, inp, out):
            recs = [e for e in self._of("resid_record") if layer in e.layers]
            pats = [(e, r, v) for e in self._of("resid_patch") for r, v in e.by_layer.get(layer, [])]
            if (not recs and not pats) or self._offset != 0:
                return None
            h = out[0] if isinstance(out, tuple) else out
            new = None
            if pats:
                new = h.clone()
                B, T = new.shape[0], new.shape[1]
                for e, r, v in pats:
                    if e.n_rows != B:
                        raise ValueError(f"patch_resid_rows has {e.n_rows} rows for a batch of {B}")
                    n = v.shape[0]
                    if n > T - 1:
                        raise ValueError(f"patch_resid_rows: row {r} has {n} positions, the forward has {T} (position 0 is never edited)")
                    if v.shape[1] != new.shape[2]:
                        raise ValueError(f"patch_resid_rows: hidden size {v.shape[1]} != {new.shape[2]}")
                    new[r, T - n:] = v.to(device=new.device, dtype=new.dtype)
            for e in recs:
                e.out[layer] = (h if new is None else new).detach().to(device=e.device, dtype=torch.float32)
            if new is None:
                return None
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return hook

    def _keep_hook(self, layer, which):
        def hook(mod, inp, out):
            self._cur[(layer, which)] = out
            return None
        return hook

    def _act_hook(self, layer):
        def hook(mod, args):
            a0 = args[0]
            a = a0
            g, v = self._cur.get((layer, "g")), self._cur.get((layer, "v"))
            self._cur.pop((layer, "g"), None)      # nothing reads them after this hook: do not hold every layer's
            self._cur.pop((layer, "v"), None)      # gate and value for the whole forward (2 x 25,600 x T per layer on 32B)
            at = self._attr()
            if at is not None and at.rule != "edge" and ({"silu", "half"} & at.parts):
                a = relp_product(g, v, "silu" in at.parts, "half" in at.parts)
            cloned = False

            def writable():
                nonlocal a, cloned
                if not cloned:
                    a = a.clone()
                    cloned = True
                return a

            for e in self._of("steer"):
                for pos, idx, val in e.groups.get(layer, []):
                    js = self._local(pos, e.scope)
                    if not js:
                        continue
                    t = writable()
                    J = torch.tensor(js, dtype=torch.long, device=t.device)[:, None]
                    I = idx.to(t.device)[None, :]
                    vv = val.to(device=t.device, dtype=t.dtype)
                    if vv.dim() == 2:                  # steer_rows: one row of values per batch row
                        if vv.shape[0] != t.shape[0]:
                            raise ValueError(f"steer_rows has {vv.shape[0]} rows of values for a batch of {t.shape[0]}")
                        vv = vv[:, None, :]
                        if e.mode == "set":
                            cur = t[:, J, I]
                            t[:, J, I] = torch.where(torch.isnan(vv), cur, vv)
                            continue
                    t[:, J, I] = vv if e.mode == "set" else t[:, J, I] + vv
            for e in self._of("dense"):
                if layer not in e.vec:
                    continue
                js = self._local(None, e.scope)
                if not js:
                    continue
                t = writable()
                vv, rm = e.on_device(layer, t.device, t.dtype)
                if rm is not None and rm.shape[0] != t.shape[0]:
                    raise ValueError(f"steer_dense_rows has {rm.shape[0]} rows for a batch of {t.shape[0]}")
                J = torch.tensor(js, dtype=torch.long, device=t.device)
                add = vv[None, None, :] if rm is None else rm[:, None, None] * vv[None, None, :]
                t[:, J, :] = t[:, J, :] + add
            for e in self._of("ablate"):
                for pos, idx, val in e.groups.get(layer, []):
                    js = self._local(pos)
                    if not js:
                        continue
                    t = writable()
                    J = torch.tensor(js, dtype=torch.long, device=t.device)[:, None]
                    I = idx.to(t.device)[None, :]
                    vv = val.to(device=t.device, dtype=t.dtype).expand(t.shape[0], len(js), len(idx))
                    if e.cond == "always":
                        t[:, J, I] = vv
                    else:
                        cur = t[:, J, I]
                        if e.cond == "act_pos":          # one pole of a neuron: only where its activation is above 0
                            mask = cur > 0
                        elif e.cond == "act_nonpos":     # the other pole: activation at or below 0
                            mask = cur <= 0
                        else:
                            gg = g[:, J, I]
                            mask = gg < 0 if e.cond == "gate_closed" else gg > e.thr
                        t[:, J, I] = torch.where(mask, vv, cur)
            for e in self._of("rows"):
                grp = e.groups.get(layer)
                if grp is None:
                    continue
                js = self._local(e.positions)
                if not js:
                    continue
                t = writable()
                r, i, val = grp
                for j in js:
                    t[r.to(t.device), j, i.to(t.device)] = val.to(device=t.device, dtype=t.dtype)
            recs = [e for e in self._of("record") if layer in e.layers]
            if at is None and not cloned and a is a0:
                for e in recs:
                    e.rec._add("gate", layer, self._offset, g)
                    e.rec._add("value", layer, self._offset, v)
                    e.rec._add("act", layer, self._offset, a0)
                return None
            if at is not None:
                if at.rule == "edge":
                    a = a.detach()
                d = torch.zeros_like(a, requires_grad=True)
                at.leaves._set(layer, a.detach(), d, g, v)
                a_in = a + d
            else:
                a_in = a
            for e in recs:
                e.rec._add("gate", layer, self._offset, g)
                e.rec._add("value", layer, self._offset, v)
                e.rec._add("act", layer, self._offset, a)
            return (a_in,)
        return hook
