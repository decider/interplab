"""The study's own operation: how surprising is a text to the model?

This file runs on the GPU host (it is shipped there with the job) and on this machine (smoke tests, the local
backend). Keep it importable without torch: import heavy packages inside the function, and do no work at import.

An op is a function ``fn(unit, ctx) -> (json_dict, arrays_or_None)``:

- ``unit["args"]`` holds what the study's ``study.py`` put there; ``unit["seed"]`` is the unit's own seed.
- ``ctx.model`` and ``ctx.tok`` are the model and tokenizer the spec names (loaded once, on first use).
- ``json_dict`` must be plain JSON (no NaN, no tensors). ``arrays`` is ``None`` or ``{name: numpy array}``; arrays
  are saved beside the JSON as one ``.npz`` file (then register the op with ``outputs=("json", "npz")``).
"""


def op_surprisal(unit, ctx):
    """``args``: texts [str]. Per text: its token count and its mean negative log-likelihood per token (nats),
    read in one teacher-forced pass. The first token is left out: it has nothing before it to predict it from."""
    import torch
    rows = []
    for text in unit["args"]["texts"]:
        ids = ctx.tok(text, return_tensors="pt").input_ids.to(ctx.model.device)
        if ids.shape[1] < 2:
            rows.append(dict(tokens=int(ids.shape[1]), nll=None))
            continue
        with torch.no_grad():
            logits = ctx.model(ids).logits[0, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="mean")
        rows.append(dict(tokens=int(ids.shape[1]), nll=float(nll)))
    return dict(rows=rows), None


EXP_OPS = {"surprisal": op_surprisal}
