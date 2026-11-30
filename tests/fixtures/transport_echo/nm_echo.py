"""Torch-free test handlers for nm_job.py. Flat host code: no interplab imports, no work at import.

Kinds: echo (writes its args back) and parts (writes N parts, some binary). Each appends its order id to ran.log, so a
test can see how often each order ran.
"""
import os


def _ran(ctx, order):
    with open(os.path.join(ctx.out_dir, "ran.log"), "a") as fh:
        fh.write(order["order_id"] + "\n")


def echo(order, ctx):
    _ran(ctx, order)
    ctx.write(".json", dict(args=order["args"], model_key=ctx.model_key, run_id=ctx.run_id,
                            restarts=ctx.restarts, deadline_unix=ctx.deadline_unix))


def parts(order, ctx):
    _ran(ctx, order)
    for i in range(int(order["args"].get("n", 2))):
        ctx.write(f"p{i:02d}.npy", bytes([i]) * 10)   # a binary part (only the allowed result extensions are written)
    ctx.write("meta.json", dict(n=order["args"].get("n", 2)))


HANDLERS = {"echo": echo, "parts": parts}
