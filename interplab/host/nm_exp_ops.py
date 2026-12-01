"""The operations ("ops") of a study behind one order kind, ``exp_ops``. Host file: siblings are imported by bare
name on the host, torch and numpy only inside ops, no work at import.

Order args: ``{"units": [{"unit_id", "part", "op", "args", "arm", "seed"}]}``. Each unit runs its op and writes
``<part>.json`` at once (so the pool fetches it the moment it exists) and, for ops that keep arrays, ``<part>.npz``.
A unit whose op raises is written as ``{"status": "error", ...}`` instead of failing the order, so one bad item does
not cost the batch and the study's ``error_share`` health check sees it; ``args.raise_errors`` turns that off.

    OPS = {"<op>": fn(unit, ctx) -> (json_dict, arrays_or_None)}

Batch ops share one resource (a model server, say) across all of an order's units of that op:

    BATCH_OPS = {"<op>": fn(units, ctx, emit)}      emit(unit, json_dict, arrays=None) as each unit finishes

``exp_ops`` hands such units to the batch function together; each emitted unit is wrapped and written like any other.
A unit the batch function does not emit (cut by the deadline or a STOP file) has no result file, so the pool sends it
again. Single-unit ops check the cut file ``STOP`` (``nm_orders.CUT_NAME``, a pool cancel) before each unit and leave
the rest of the order unrun; a batch op reads it itself. If the batch function raises, every unit not yet emitted
becomes an error result. ``OPS[<op>]`` runs the same function on one unit, so the local backend works unchanged.

**A study's own ops** come from its own host files, named in the config's ``exp.op_modules``. Each defines
``EXP_OPS`` (and, if it wants, ``EXP_BATCH_OPS``) in the shapes above; ``load_plugins`` adds them to the tables
before the first unit runs. The sandbox side registers the same names with ``interplab.exp.ops.register_op``.
"""
import os
import time
import traceback

if __package__:
    from . import nm_exp_agent as AG
else:
    import nm_exp_agent as AG


def _torch():
    import torch
    return torch


def _sites(ctx, items):
    if __package__:
        from . import nm_hooks
    else:
        import nm_hooks
    return nm_hooks.sites_from_json([{"neuron_id": x} if isinstance(x, str) else x for x in items])


# ------------------------------------------------------------------------------------------------ ops
def op_echo(unit, ctx):
    return dict(echo=unit.get("args", {})), None


def op_generate(unit, ctx):
    """``args``: prompts [str | messages], max_new_tokens, temperature, n (samples per prompt), enable_thinking
    (optional: true or false for chat templates that have a thinking switch; left out, the template decides). Keeps
    thinking and whether each reply hit max_new_tokens (``cut``)."""
    a = unit["args"]
    pol = AG.HFPolicy(ctx.model, ctx.tok, seed=int(unit.get("seed", 0)), temperature=float(a.get("temperature", 0.7)),
                      enable_thinking=a.get("enable_thinking"))
    out = []
    for i, p in enumerate(a["prompts"]):
        msgs = [dict(role="user", content=p)] if isinstance(p, str) else p
        for k in range(int(a.get("n", 1))):
            r = pol.reply(msgs, int(a["max_new_tokens"]))
            out.append(dict(prompt=i, sample=k, **r))
    return dict(samples=out, cut_at_cap=sum(s["cut"] for s in out), n=len(out)), None


def op_agent_episode(unit, ctx):
    """``args``: env (file_workspace | code_sandbox), task {prompt, files, tests, system}, limits {max_turns,
    max_tool_calls, max_new_tokens}, temperature, enable_thinking (optional, as for ``generate``)."""
    a = unit["args"]
    pol = AG.HFPolicy(ctx.model, ctx.tok, seed=int(unit.get("seed", 0)), temperature=float(a.get("temperature", 0.7)),
                      enable_thinking=a.get("enable_thinking"))
    ep = AG.run_episode(pol, AG.make_env(a["env"], a["task"]), a["task"], a["limits"])
    return dict(episode=ep, cut_at_cap=int(ep["cut_at_cap"])), None


def _forward_acts(ctx, texts, layers, neurons):
    """Per text: {layer: [T, k]} activations of the chosen neurons (all neurons of a layer when none are named)."""
    t = _torch()
    cols = None
    if neurons:
        cols = {}
        for s in _sites(ctx, neurons):
            cols.setdefault(s.layer, []).append(s.index)
        layers = sorted(cols)
    rows = []
    for text in texts:
        ids = ctx.tok(text, return_tensors="pt").input_ids.to(ctx.model.device)
        with t.no_grad(), ctx.hooks.record(layers=layers, columns=cols, names=("act",)) as rec:
            ctx.model(ids)
        rows.append({L: rec.act(L)[0].float().cpu() for L in layers})
    return rows, layers, cols


def _sha256_ids(ids):
    """sha256 of a list of token ids, as the sandbox computes it for a record unit's inputs."""
    import hashlib
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def span_reduction(layers, spans, last, poles=False):
    """A nm_hooks Recording that keeps, per layer, only the mean of the MLP activation over each named span
    (``spans`` {name: [lo, hi)}, absolute positions) and the activation at each named position (``last`` {name: pos}),
    as float32 sums on the activation's own device. Works for one full forward and for a chunked forward with a cache
    (each chunk adds to the sums at its absolute offset). After the forward, ``vectors()`` gives {name: [L, I] float32}
    on the CPU. Built here, not at import, so this file imports without torch.
    Additive: with ``poles`` each span also gives ``<name>_pos`` and ``<name>_neg``, the span means of max(a, 0) and
    min(a, 0): each neuron's two poles kept apart (their sum is the plain mean)."""
    if __package__:
        from . import nm_hooks as NH
    else:
        import nm_hooks as NH
    spans = {str(k): (int(v[0]), int(v[1])) for k, v in spans.items()}
    last = {str(k): int(v) for k, v in last.items()}

    class SpanReduction(NH.Recording):
        def __init__(self):
            super().__init__(layers, "cpu", names={"act"})
            self.sums, self.seen = {}, {}

        def _start(self):
            pass

        def _add(self, name, layer, offset, t):
            if name != "act":
                return
            x = t.detach()[0]
            n = x.shape[0]
            d = self.sums.setdefault(layer, {})
            for k, (lo, hi) in spans.items():
                a, b = max(lo, offset), min(hi, offset + n)
                if b > a:
                    xs = x[a - offset:b - offset].float()
                    parts = {k: xs.sum(0)}
                    if poles:
                        parts[k + "_pos"] = xs.clamp(min=0).sum(0)
                        parts[k + "_neg"] = xs.clamp(max=0).sum(0)
                    for kk, s in parts.items():
                        d[kk] = s if kk not in d else d[kk] + s
                    self.seen[(layer, k)] = self.seen.get((layer, k), 0) + (b - a)
            for k, p in last.items():
                if offset <= p < offset + n:
                    d["@" + k] = x[p - offset].float().clone()
                    self.seen[(layer, "@" + k)] = 1

        def vectors(self):
            import torch
            out = {}
            for k, (lo, hi) in spans.items():
                if any(self.seen.get((L, k), 0) != hi - lo for L in layers):
                    raise ValueError(f"span {k} [{lo}, {hi}) was not covered by the forward")
                for kk in ((k, k + "_pos", k + "_neg") if poles else (k,)):
                    out[kk] = torch.stack([self.sums[L][kk] / (hi - lo) for L in layers]).cpu()
            for k in last:
                if any((L, "@" + k) not in self.seen for L in layers):
                    raise ValueError(f"position {k} ({last[k]}) was not covered by the forward")
                out[k] = torch.stack([self.sums[L]["@" + k] for L in layers]).cpu()
            return out
    return SpanReduction()


def _is_oom(e):
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def _record_input(ctx, inp, layers, chunk_tokens):
    """One teacher-forced forward over ``inp['ids']`` with span reductions; a run out of memory retries as a chunked
    forward with a cache. Returns ({name: [L, I] float32 CPU tensor}, chunked: bool)."""
    t = _torch()
    dev = next(ctx.model.parameters()).device
    ids = [int(i) for i in inp["ids"]]
    spans, last = inp.get("spans") or {}, inp.get("last") or {}
    force = bool(inp.get("force_chunked"))         # tests only: take the chunked path without an OOM
    poles = bool(inp.get("poles"))                 # also the two poles of each span mean
    if not force:
        try:
            r = span_reduction(layers, spans, last, poles)
            with t.no_grad(), ctx.hooks.record(layers=layers, into=r):
                ctx.hooks.base(input_ids=t.tensor([ids], dtype=t.long, device=dev), use_cache=False)
            return r.vectors(), False
        except Exception as e:   # noqa: BLE001  only an out-of-memory error is retried
            if not _is_oom(e):
                raise
            del e
            if dev.type == "cuda":
                t.cuda.empty_cache()
    r = span_reduction(layers, spans, last, poles)
    cache = None
    with t.no_grad(), ctx.hooks.record(layers=layers, into=r):
        for s in range(0, len(ids), int(chunk_tokens)):
            out = ctx.hooks.base(input_ids=t.tensor([ids[s:s + int(chunk_tokens)]], dtype=t.long, device=dev),
                                 past_key_values=cache, use_cache=True)
            cache = out.past_key_values
    del cache
    return r.vectors(), True


def op_record_ids(unit, ctx):
    """Additive: the ``record`` op over given token ids. ``args``: inputs [{id, ids, sha256, spans {name:
    [lo, hi)}, last {name: position}, poles}], layers (default all), chunk_tokens (the chunked retry, default 2048), dtype
    (float16). Each input's sha256 (``_sha256_ids``) is checked first; a mismatch, a forward that fails twice or a
    non-finite value marks that input not ok and keeps no arrays for it. Arrays ``<input id>__<name>`` [L, I] (every
    neuron of each layer). The host never holds the full [tokens, I] activations of all layers: each layer is reduced on
    its own device in the hook."""
    import numpy as np
    t = _torch()
    a = unit["args"]
    layers = list(range(ctx.hooks.n_layers)) if a.get("layers") is None else [int(x) for x in a["layers"]]
    dt = np.float16 if a.get("dtype", "float16") == "float16" else np.float32
    rows, arrays = [], {}
    for inp in a["inputs"]:
        iid = str(inp["id"])
        if "__" in iid:
            raise ValueError(f"input id {iid!r} may not hold '__'")
        row = dict(id=iid, n_tokens=len(inp["ids"]), spans=inp.get("spans") or {}, last=inp.get("last") or {},
                   sha_ok=_sha256_ids(inp["ids"]) == inp["sha256"], ok=False, chunked=False, error=None, nonfinite=0)
        t0 = time.time()
        if row["sha_ok"]:
            try:
                vecs, row["chunked"] = _record_input(ctx, inp, layers, int(a.get("chunk_tokens", 2048)))
                bad = sum(int((~t.isfinite(v)).sum()) for v in vecs.values())
                row["nonfinite"] = bad
                if bad == 0:
                    for k, v in vecs.items():
                        arrays[f"{iid}__{k}"] = v.numpy().astype(dt)
                    row["ok"] = True
            except Exception as e:   # noqa: BLE001  the input is dropped and named; the unit goes on
                row["error"] = f"{type(e).__name__}: {e}"[:500]
        row["seconds"] = round(time.time() - t0, 3)
        rows.append(row)
    meta = dict(mode="ids", layers=layers, n_neurons=int(ctx.hooks.n_neurons), dtype=np.dtype(dt).name, inputs=rows,
                n_ok=sum(r["ok"] for r in rows), n_inputs=len(rows), n_tokens=sum(r["n_tokens"] for r in rows),
                health=dict(sha_mismatch=sum(not r["sha_ok"] for r in rows), failed=sum(r["sha_ok"] and not r["ok"] for r in rows),
                            nonfinite=sum(r["nonfinite"] for r in rows), chunked=sum(r["chunked"] for r in rows)))
    return meta, arrays or None


def op_record(unit, ctx):
    """Teacher-forced pass that keeps activations. ``args``: texts, layers or neurons, reduce (max | mean | last |
    none). ``none`` keeps every position (arrays ``t<i>_L<layer>``); the others keep [n_texts, k] per layer. Position 0
    is left out of the reductions (it is the attention sink). Additive: ``args.inputs`` (token ids with their sha256, and span
    reductions) in place of ``texts`` runs ``op_record_ids``; units with ``texts`` are unchanged."""
    import numpy as np
    a = unit["args"]
    if "inputs" in a:
        return op_record_ids(unit, ctx)
    rows, layers, cols = _forward_acts(ctx, a["texts"], a.get("layers"), a.get("neurons"))
    red = a.get("reduce", "max")
    arrays = {}
    for L in layers:
        if red == "none":
            for i, r in enumerate(rows):
                arrays[f"t{i}_L{L}"] = r[L].numpy().astype(np.float32)
            continue
        vals = []
        for r in rows:
            x = r[L][1:] if r[L].shape[0] > 1 else r[L]
            vals.append((x.max(0).values if red == "max" else x.mean(0) if red == "mean" else x[-1]).numpy())
        arrays[f"L{L}"] = np.stack(vals).astype(np.float32)
    meta = dict(layers=layers, reduce=red, n_texts=len(rows), columns={str(k): v for k, v in (cols or {}).items()},
                shapes={k: list(v.shape) for k, v in arrays.items()})
    return meta, arrays


def _margins(ctx, a, edit):
    """Logit margin (target minus foil, last prompt position) for each prompt, under ``edit`` (a context or None)."""
    t = _torch()
    out = []
    for p, tgt, foil in zip(a["prompts"], a["targets"], a["foils"]):
        ids = ctx.tok(p, return_tensors="pt").input_ids.to(ctx.model.device)
        ti = ctx.tok(tgt, add_special_tokens=False).input_ids[0]
        fi = ctx.tok(foil, add_special_tokens=False).input_ids[0]
        with t.no_grad():
            if edit is None:
                logits = ctx.model(ids).logits
            else:
                with edit():
                    logits = ctx.model(ids).logits
        z = logits[0, -1].float()
        out.append(float(z[ti] - z[fi]))
    return out


def op_ablate(unit, ctx):
    """``args``: prompts, targets, foils, neurons, baseline (zero). Margins without and with the neurons ablated."""
    a = unit["args"]
    sites = _sites(ctx, a["neurons"])
    base = _margins(ctx, a, None)
    ed = _margins(ctx, a, lambda: ctx.hooks.ablate(sites, baseline=a.get("baseline", "zero")))
    return dict(base=base, edited=ed, delta=[e - b for e, b in zip(ed, base)]), None


def op_steer(unit, ctx):
    """``args``: prompts, targets, foils, neurons, mode (set | add), value, scope. Margins without and with steering."""
    a = unit["args"]
    sites = _sites(ctx, a["neurons"])
    base = _margins(ctx, a, None)
    ed = _margins(ctx, a, lambda: ctx.hooks.steer(sites, a.get("mode", "add"), float(a["value"]),
                                                  scope=a.get("scope", "all")))
    return dict(base=base, edited=ed, delta=[e - b for e, b in zip(ed, base)]), None


TRACE_RULES = ("gxa", "relp")


def _prompt_ids(ctx, p, enable_thinking=None):
    """Token ids [1, T] of one prompt: a string is tokenized as is (as ``ablate`` and ``steer`` do); a list of
    {role, content} messages goes through the chat template with the generation prompt added."""
    t = _torch()
    if isinstance(p, str):
        ids = ctx.tok(p, return_tensors="pt").input_ids
    else:
        kw = {} if enable_thinking is None else {"enable_thinking": bool(enable_thinking)}
        ids = ctx.tok.apply_chat_template(list(p), add_generation_prompt=True, return_tensors="pt", **kw)
        if not isinstance(ids, t.Tensor):
            ids = ids["input_ids"]
    return ids.to(next(ctx.model.parameters()).device)


def _token(ctx, text):
    """The first token of ``text`` (no special tokens), the convention of ``ablate`` and ``steer``."""
    ids = ctx.tok(text, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError(f"target or foil {text!r} has no tokens")
    return int(ids[0])


def _last_logits(ctx, ids):
    """Logits at the last position, float32 [V]. Asks the model for the last position only (saves a [T, V] tensor)."""
    try:
        out = ctx.model(ids, logits_to_keep=1, use_cache=False)
    except TypeError:
        out = ctx.model(ids, use_cache=False)
    return out.logits[0, -1].float()


def trace_objective(logits, ti, fi):
    """log p(target) - log p(foil) from last-position logits; log p(target) alone when ``fi`` is None."""
    t = _torch()
    lp = t.log_softmax(logits.float(), -1)
    return lp[ti] - lp[fi] if fi is not None else lp[ti]


def _measure(ctx, ids, ti, fi, edit=None):
    t = _torch()
    with t.no_grad():
        if edit is None:
            return float(trace_objective(_last_logits(ctx, ids), ti, fi))
        with edit():
            return float(trace_objective(_last_logits(ctx, ids), ti, fi))


def _trace_scores(ctx, ids, ti, fi, layers, rule):
    """One forward with attribution on and one backward. Returns (objective, last [L, I], summed [L, I]) as float32
    CPU tensors: ``last`` is the Leaves score at the last position, ``summed`` the same score summed over positions
    1..T-1 (position 0, the attention sink, is never edited, so it is left out). The graph is freed before return."""
    t = _torch()
    with t.enable_grad(), ctx.hooks.attribution(rule=rule, baseline="zero") as lv:
        obj = trace_objective(_last_logits(ctx, ids), ti, fi)
        grads = t.autograd.grad(obj, lv.inputs(layers, embed=False))
        last, summed = [], []
        for L, g in zip(layers, grads):
            s = lv.score(L, grad=g)[0]                     # [T, I] float32: (a - 0) * d objective / d a
            last.append(s[-1].detach().cpu())
            summed.append(s[1:].sum(0).detach().cpu())
            del s
        value = float(obj.detach())
        del obj, grads
    return value, t.stack(last), t.stack(summed)


def _rows(layers, score, idx):
    """[{neuron_id, layer, neuron, score}] for flat indices ``idx`` into a [L, I] score array."""
    n = score.shape[1]
    out = []
    for j in idx:
        L, i = layers[int(j) // n], int(j) % n
        out.append(dict(neuron_id=f"L{L}/N{i}", layer=L, neuron=i, score=float(score.reshape(-1)[int(j)])))
    return out


def op_trace(unit, ctx):
    """Which MLP neurons push the next token toward a target. ``args``: prompts [str | messages], targets, foils
    (optional; null for none), layers (default all), rule (gxa | relp, default gxa), top_k (default 20), save_full
    (default false), enable_thinking (chat prompts only). Per prompt: objective = log p(target) - log p(foil) at the last
    prompt position (log p(target) alone without a foil); score of neuron i at layer L = a * d objective / d a, its
    activation times the gradient (``gxa``: plain autograd; ``relp``: the RelP backward rules of ``nm_hooks``), at the
    last position (the ranked view, ``top``) and summed over positions >= 1 (``top_sum``). Then ``edit_check``: the
    objective again with the top_k neurons (by |last-position score|) set to zero at every position >= 1, and with
    the same number of seeded random neurons from the same layers set to zero; ``top`` and ``random`` are the changes.
    Arrays (only with save_full): ``p<i>_last`` and ``p<i>_sum``, [layers, neurons] float32."""
    import numpy as np
    t = _torch()
    a = unit["args"]
    if isinstance(a["prompts"], str):
        raise ValueError("prompts must be a list of prompts, not one string")
    prompts = list(a["prompts"])
    n = len(prompts)

    def per_prompt(key):
        v = a.get(key)
        if v is None or isinstance(v, str):
            return [v] * n
        v = list(v)
        if len(v) != n:
            raise ValueError(f"{key} has {len(v)} entries for {n} prompts")
        return v
    targets, foils = per_prompt("targets"), per_prompt("foils")
    if any(x is None for x in targets):
        raise ValueError("every prompt needs a target")
    rule = a.get("rule", "gxa")
    if rule not in TRACE_RULES:
        raise ValueError(f"rule must be one of {TRACE_RULES}, got {rule!r}")
    nl, ni = ctx.hooks.n_layers, ctx.hooks.n_neurons
    layers = list(range(nl)) if a.get("layers") is None else sorted(set(int(x) for x in a["layers"]))
    if not layers or not all(0 <= L < nl for L in layers):
        raise ValueError(f"layers must be in [0, {nl})")
    top_k = int(a.get("top_k", 20))
    if not 1 <= top_k <= len(layers) * ni:
        raise ValueError(f"top_k must be between 1 and {len(layers) * ni}")
    seed = int(unit.get("seed", 0)) & 0x7FFFFFFF
    dev = next(ctx.model.parameters()).device
    rows, arrays = [], {}
    for p_i, (p, tgt, foil) in enumerate(zip(prompts, targets, foils)):
        ids = _prompt_ids(ctx, p, a.get("enable_thinking"))
        if ids.shape[1] < 2:
            raise ValueError(f"prompt {p_i} has {ids.shape[1]} token; it needs at least 2 (position 0 is never edited)")
        ti = _token(ctx, tgt)
        fi = None if foil is None else _token(ctx, foil)
        value, last, summed = _trace_scores(ctx, ids, ti, fi, layers, rule)
        if not (bool(t.isfinite(last).all()) and bool(t.isfinite(summed).all()) and np.isfinite(value)):
            raise ValueError(f"prompt {p_i}: the trace gave a value that is not finite")
        k = top_k
        top_idx = t.argsort(last.reshape(-1).abs(), descending=True)[:k].tolist()
        top_sum_idx = t.argsort(summed.reshape(-1).abs(), descending=True)[:k].tolist()
        top = _rows(layers, last, top_idx)
        top_sites = [(r["layer"], r["neuron"]) for r in top]
        # seeded random neurons, as many per layer as the top set has, from the neurons not in it
        rng = np.random.default_rng([seed, p_i])
        rand_sites = []
        for L in layers:
            chosen = {i for LL, i in top_sites if LL == L}
            if not chosen:
                continue
            pool = np.array([i for i in range(ni) if i not in chosen])
            m = min(len(chosen), len(pool))
            rand_sites += [(L, int(i)) for i in sorted(rng.choice(pool, size=m, replace=False))]
        if __package__:
            from . import nm_hooks as NH
        else:
            import nm_hooks as NH
        base = _measure(ctx, ids, ti, fi)
        top_ed = _measure(ctx, ids, ti, fi, lambda: ctx.hooks.ablate([NH.Site(L, i) for L, i in top_sites]))
        rand_ed = _measure(ctx, ids, ti, fi, lambda: ctx.hooks.ablate([NH.Site(L, i) for L, i in rand_sites]))
        flat_sum = summed.reshape(-1)
        predicted = -float(sum(flat_sum[layers.index(L) * ni + i] for L, i in top_sites))
        rows.append(dict(
            prompt=p_i, n_tokens=int(ids.shape[1]),
            target=dict(text=tgt, id=ti, token=ctx.tok.decode([ti])),
            foil=None if fi is None else dict(text=foil, id=fi, token=ctx.tok.decode([fi])),
            objective=value, score_total=float(last.sum()),
            top=top, top_sum=_rows(layers, summed, top_sum_idx),
            layer_totals=[dict(layer=L, last=float(last[j].sum()), last_abs=float(last[j].abs().sum()),
                               all=float(summed[j].sum()), all_abs=float(summed[j].abs().sum()))
                          for j, L in enumerate(layers)],
            edit_check=dict(base=base, top=top_ed - base, random=rand_ed - base, top_edited=top_ed,
                            random_edited=rand_ed, predicted_top=predicted, n_top=len(top_sites),
                            n_random=len(rand_sites), random_neurons=[f"L{L}/N{i}" for L, i in rand_sites])))
        if a.get("save_full"):
            arrays[f"p{p_i}_last"] = last.numpy().astype(np.float32)
            arrays[f"p{p_i}_sum"] = summed.numpy().astype(np.float32)
        del ids, last, summed
        if dev.type == "cuda":
            t.cuda.empty_cache()
    mean = (lambda xs: float(sum(xs) / len(xs)) if xs else None)
    return dict(rule=rule, view="last", layers=layers, n_neurons=int(ni), top_k=top_k, prompts=rows,
                edit_check=dict(top=mean([r["edit_check"]["top"] for r in rows]),
                                random=mean([r["edit_check"]["random"] for r in rows]),
                                top_abs=mean([abs(r["edit_check"]["top"]) for r in rows]),
                                random_abs=mean([abs(r["edit_check"]["random"]) for r in rows]))), arrays or None


def op_score_text(unit, ctx):
    """``args``: texts, neurons. Peak activation of each neuron on each text over positions >= 1."""
    a = unit["args"]
    rows, layers, cols = _forward_acts(ctx, a["texts"], None, a["neurons"])
    order = [(s.layer, cols[s.layer].index(s.index)) for s in _sites(ctx, a["neurons"])]
    scores = []
    for r in rows:
        scores.append([float((r[L][1:] if r[L].shape[0] > 1 else r[L])[:, j].max()) for L, j in order])
    return dict(neurons=list(a["neurons"]), scores=scores), None


BATCH_OPS = {}


def _single(batch_fn):
    """The one-unit form of a batch op (the local backend and ``run_unit``)."""
    def op(unit, ctx):
        got = []
        batch_fn([unit], ctx, lambda u, res, arrays=None: got.append((res, arrays)))
        if not got:
            raise RuntimeError("the batch op ended without a result for this unit (cut by the deadline or a STOP file)")
        return got[0]
    return op


OPS = {"echo": op_echo, "generate": op_generate, "agent_episode": op_agent_episode, "record": op_record,
       "ablate": op_ablate, "steer": op_steer, "score_text": op_score_text, "trace": op_trace}
BUILTIN = frozenset(OPS)
PLUGINS = {}     # module name -> module, once its ops are in the tables


def load_plugins(names, paths=None):
    """Add the ops of a study's own host files to ``OPS`` and ``BATCH_OPS``. ``names``: module names (file names
    without ``.py``). On the GPU host the files sit flat beside this one, so a bare import finds them; on this machine
    ``paths`` ({name: file path}) says where each is. A plug-in may not redefine a built-in op or another plug-in's.
    Loading the same module again is a no-op. Returns the op names added."""
    import importlib
    import importlib.util
    import sys
    added = []
    for name in names or ():
        if name in PLUGINS:
            continue
        path = (paths or {}).get(name)
        if path:
            sp = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(sp)
            sys.modules[name] = mod
            sp.loader.exec_module(mod)
        else:
            mod = importlib.import_module(name)
        single = dict(getattr(mod, "EXP_OPS", None) or {})
        batch = dict(getattr(mod, "EXP_BATCH_OPS", None) or {})
        if not single and not batch:
            raise ValueError(f"op module {name!r} defines neither EXP_OPS nor EXP_BATCH_OPS")
        for op in list(single) + list(batch):
            if op in OPS or op in BATCH_OPS or op in added:
                raise ValueError(f"op module {name!r}: the op {op!r} is already defined")
            added.append(op)
        OPS.update(single)
        for op, fn in batch.items():
            BATCH_OPS[op] = fn
            OPS[op] = _single(fn)
        PLUGINS[name] = mod
    return added


def _cfg_plugins(ctx):
    """The op modules the config names (``exp.op_modules``); none when the config has no such entry."""
    try:
        return list(ctx.cfg["exp.op_modules"])
    except (KeyError, TypeError, AttributeError):
        return []


def run_unit(unit, ctx, raise_errors=False, ops=None):
    """(json_dict, arrays) for one unit; errors become a result unless ``raise_errors``. ``ops``: another op table
    (the sandbox's API ops use the same wrapping)."""
    t0 = time.time()
    try:
        res, arrays = (ops or OPS)[unit["op"]](unit, ctx)
        res = dict(status="ok", **res)
    except Exception as e:
        if raise_errors:
            raise
        res, arrays = dict(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:]), None
    res.update(unit_id=unit["unit_id"], op=unit["op"], arm=unit.get("arm"), seconds=round(time.time() - t0, 3))
    return res, arrays


def _wrap(unit, res, t0, error=None):
    res = dict(status="ok", **res) if error is None else dict(status="error", error=error[0], trace=error[1])
    res.update(unit_id=unit["unit_id"], op=unit["op"], arm=unit.get("arm"), seconds=round(time.time() - t0, 3))
    return res


def _put(ctx, u, res, arrays):
    if arrays:
        import io
        import numpy as np

        def save(fh, arrays=arrays):
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            fh.write(buf.getvalue())
        ctx.write(f"{u['part']}.npz", save)
    ctx.write(f"{u['part']}.json", res)


def run_batch(op, units, ctx, raise_errors=False, put=None):
    """Run a batch op over ``units``; ``put(unit, wrapped_result, arrays)`` writes each one. Returns the ids written."""
    t0 = time.time()
    done = []

    def emit(u, res, arrays=None):
        if u["unit_id"] in done:
            raise ValueError(f"unit {u['unit_id']} emitted twice")
        put(u, _wrap(u, res, t0), arrays)
        done.append(u["unit_id"])
    try:
        BATCH_OPS[op](units, ctx, emit)
    except Exception as e:
        if raise_errors:
            raise
        err = (f"{type(e).__name__}: {e}", traceback.format_exc()[-2000:])
        for u in units:
            if u["unit_id"] not in done:
                put(u, _wrap(u, {}, t0, err), None)
                done.append(u["unit_id"])
    return done


def _cut(ctx):
    """True once the sandbox sent the cut file (``nm_orders.CUT_NAME``): a pool cancel."""
    d = getattr(ctx, "out_dir", None)
    return bool(d) and os.path.exists(os.path.join(d, "STOP"))


def exp_ops(order, ctx):
    a = order["args"]
    units = a["units"]
    load_plugins(_cfg_plugins(ctx))
    raise_errors = bool(a.get("raise_errors"))
    n = [0]

    def put(u, res, arrays):
        _put(ctx, u, res, arrays)
        n[0] += 1
        ctx.status(stage="exp_ops", done=n[0], total=len(units))
    batched = set()
    for u in units:
        if u["op"] in BATCH_OPS:
            if u["op"] not in batched:
                batched.add(u["op"])
                run_batch(u["op"], [x for x in units if x["op"] == u["op"]], ctx, raise_errors, put)
            continue
        if _cut(ctx):
            return                    # the rest have no result file; the pool puts them back
        res, arrays = run_unit(u, ctx, raise_errors)
        put(u, res, arrays)


HANDLERS = {"exp_ops": exp_ops}
