"""Pinned model loader for the study host (host file: no `studygate` imports, no work at import time).

`load()` gives the model and tokenizer at one full commit SHA (model and tokenizer at the same revision unless told
otherwise), in eval mode, with every parameter `requires_grad=False`, SDPA attention by default and eager on request, sizes read from `model.config`
 and the model key. It never sends a token: repos must be public and ungated (no credentials on GPU
hosts), so `token=False` is passed to every download.

Generation: Qwen3 checkpoints ship `do_sample: true, temperature 0.6, top_k 20, top_p 0.95`
in `generation_config.json`. `greedy_kwargs()` overrides all of them; `generation_record()` is what goes into `runs`.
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

    def record(self):
        """The `runs` fields this load fixes."""
        return {"model_id": self.repo, "revision": self.revision, "model_key": self.model_key,
                "tokenizer_revision": self.tokenizer_revision, "dtype": self.dtype, "attn_implementation": self.attn,
                "n_layers": self.n_layers, "n_neurons": self.n_neurons, **versions()}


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


def dtype_name(model):
    return str(next(model.parameters()).dtype).replace("torch.", "")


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


def greedy_kwargs(model, max_new_tokens):
    """Explicit greedy settings for `generate()` that override the checkpoint's sampling defaults."""
    tr = importlib.import_module("transformers")
    gc = tr.GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=int(max_new_tokens), temperature=1.0,
                             top_p=1.0, repetition_penalty=1.0,
                             eos_token_id=model.generation_config.eos_token_id,
                             pad_token_id=model.generation_config.pad_token_id
                             if model.generation_config.pad_token_id is not None
                             else model.generation_config.eos_token_id)
    return {"generation_config": gc}


def generation_record(kwargs):
    """JSON form of the generate() arguments, for `runs.generation`."""
    out = {}
    for k, v in kwargs.items():
        if hasattr(v, "to_dict"):
            d = v.to_dict()
            out[k] = {f: d.get(f) for f in ("do_sample", "num_beams", "max_new_tokens", "temperature", "top_k",
                                            "top_p", "repetition_penalty", "eos_token_id", "pad_token_id")}
        else:
            out[k] = v
    return out
