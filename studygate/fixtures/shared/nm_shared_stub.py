"""Test host module for the shared GPU host (nm_shared.py): two order kinds and a torch-free model loader.

Flat host code: no kit imports, no work at import. Shipped only by the shared-host smoke test and its tests.

Kinds: ``touch`` (loads the model through ctx.model and writes which loaded model it got: the cache's serial, whether
it was reused, the worker's pid) and ``leave_hook`` (registers a forward hook on the model and leaves it, as a study
that ends with a LoRA adapter active would). As a loader module (shared.json ``loader_module``, honored only under
STUDYGATE_TEST=1) it gives a stub model with the parts nm_shared looks at (``modules()`` and hook dicts), so the cache,
the model swap and the hook check run without torch.
"""
import gc
import os
import time


class _Module:
    def __init__(self):
        self._forward_hooks, self._forward_pre_hooks = {}, {}

    def register_forward_hook(self, fn):
        self._forward_hooks[len(self._forward_hooks)] = fn


class StubModel(_Module):
    def __init__(self, key):
        super().__init__()
        self.key, self.layers = key, [_Module(), _Module()]

    def modules(self):
        return [self] + self.layers


def load(ctx):
    time.sleep(0.2)   # a load takes time, so the slot's load_seconds is visible
    return StubModel(ctx.model_key), object()


def tokenizer(cfg):
    return object()


def free():
    gc.collect()


def touch(order, ctx):
    m = ctx.model
    ctx.write(".json", dict(args=order["args"], serial=getattr(ctx, "model_serial", None),
                            reused=getattr(ctx, "model_reused", None), pid=os.getpid(), model_key=ctx.model_key,
                            stub=type(m).__name__ == "StubModel"))   # by name: each slot imports this module afresh


def leave_hook(order, ctx):
    ctx.model.register_forward_hook(lambda *a, **k: None)
    ctx.write(".json", dict(args=order["args"], left_hook=True))


HANDLERS = {"touch": touch, "leave_hook": leave_hook}
