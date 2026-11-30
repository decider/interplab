"""Torch-free test handlers for nm_job.py. Flat host code: no kit imports, no work at import.

Kinds: echo (writes its args back), parts (writes N parts), big (writes more than the result limit), boom (raises),
crash (the process dies, once per order unless args.always), ckpt (a restart kind: writes a checkpoint, fails
until ctx.restarts reaches args.fail_until, then resumes from the checkpoint), slow (sleeps args.s seconds),
count (appends its order id to ran.log, so a test can see how often each order ran).
"""
import json
import os
import time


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


def big(order, ctx):
    _ran(ctx, order)
    ctx.write("small.json", {"ok": True})
    ctx.write("huge.npy", b"x" * (int(ctx.cfg["orders.result_max_bytes"]) + 1))


def boom(order, ctx):
    _ran(ctx, order)
    ctx.write(".json", {"partial": True})
    raise RuntimeError("planted failure")


def crash(order, ctx):
    _ran(ctx, order)
    if order["args"].get("always") or ctx.restarts == 0:
        os._exit(9)
    ctx.write(".json", dict(restarts=ctx.restarts))


def ckpt(order, ctx):
    _ran(ctx, order)
    have = ctx.checkpoints()
    start = 0
    if have:
        k = max(have)
        with open(os.path.join(ctx.out_dir, f"nm_ckpt_{k}_index.json")) as fh:
            start = json.load(fh)["next_chunk"]
    for chunk in range(start, int(order["args"]["chunks"])):
        ctx.write_checkpoint(chunk, "00", b"state%d" % chunk)
        ctx.write_checkpoint(chunk, "index", dict(next_chunk=chunk + 1))
        ctx.prune_checkpoints()
        if ctx.restarts < int(order["args"].get("fail_until", 0)) and chunk == start:
            raise RuntimeError("planted failure after a checkpoint")
    ctx.write(".json", dict(resumed_from=start, restarts=ctx.restarts))


def slow(order, ctx):
    _ran(ctx, order)
    time.sleep(float(order["args"].get("s", 1.0)))
    ctx.write(".json", {"slept": order["args"].get("s", 1.0)})


HANDLERS = {"echo": echo, "parts": parts, "big": big, "boom": boom, "crash": crash, "ckpt": ckpt, "slow": slow}
