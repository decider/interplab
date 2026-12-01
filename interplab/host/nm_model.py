"""Pinned model loader for the study host (host file: no `interplab` imports, no work at import time).

`load()` gives the model and tokenizer at one full commit SHA (model and tokenizer at the same revision unless told
otherwise), in eval mode, with every parameter `requires_grad=False`, SDPA attention by default and eager on request, sizes read from `model.config`
 and the model key. It never sends a token: repos must be public and ungated (no credentials on GPU
hosts), so `token=False` is passed to every download.
"""
import importlib
import re

import torch

if __package__:
    from . import nm_ids
else:
    import nm_ids

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}
ATTN = ("sdpa", "eager")
_SHA = re.compile(r"^[0-9a-f]{40}$")


class Loaded:
    """What `load` returns: model, tok, model_key, sizes and settings, as one object."""

    def __init__(self, model, tok, repo, revision, tokenizer_revision, dtype, attn):
        self.model, self.tok = model, tok
        self.repo, self.revision, self.tokenizer_revision = repo, revision, tokenizer_revision
        self.dtype, self.attn = dtype, attn
        self.model_key = nm_ids.model_key(repo, revision)
        self.n_layers, self.n_neurons = sizes(model)


def sizes(model):
    """(num_hidden_layers, intermediate_size) from model.config: never hard-coded."""
    c = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    return int(c.num_hidden_layers), int(c.intermediate_size)


def freeze(model):
    """Eval mode and requires_grad=False on every parameter (attribution needs frozen parameters). Returns the model."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load(repo, revision, dtype="bfloat16", attn="sdpa", device="cpu", tokenizer_revision=None, tokenizer_repo=None):
    """Load `repo` at the full commit SHA `revision`. dtype: bfloat16 | float32 | float16; attn: sdpa | eager.
    The tokenizer comes from `tokenizer_repo` (default `repo`) at `tokenizer_revision` (default `revision`)."""
    if not isinstance(revision, str) or not _SHA.match(revision):
        raise ValueError(f"revision must be a full 40-hex commit SHA, got {revision!r} (pin every revision)")
    tokenizer_revision = tokenizer_revision or revision
    if not _SHA.match(tokenizer_revision):
        raise ValueError(f"tokenizer revision must be a full commit SHA, got {tokenizer_revision!r}")
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}, got {dtype!r}")
    if attn not in ATTN:
        raise ValueError(f"attn must be one of {ATTN}, got {attn!r}")
    tr = importlib.import_module("transformers")
    tok = tr.AutoTokenizer.from_pretrained(tokenizer_repo or repo, revision=tokenizer_revision, token=False)
    model = tr.AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=DTYPES[dtype],
                                                    attn_implementation=attn, token=False)
    model.to(device)
    freeze(model)
    return Loaded(model, tok, repo, revision, tokenizer_revision, dtype, attn)


def versions():
    tr = importlib.import_module("transformers")
    return {"torch": torch.__version__.split("+")[0], "transformers": tr.__version__}


def check_pins(torch_pin, transformers_pin):
    """Raise unless the installed torch and transformers match the pin (config `pins.torch`, `pins.transformers`)."""
    v = versions()
    bad = {k: (v[k], want) for k, want in (("torch", torch_pin), ("transformers", transformers_pin)) if v[k] != want}
    if bad:
        raise RuntimeError(f"package versions differ from the pin: {bad}")
    return v
