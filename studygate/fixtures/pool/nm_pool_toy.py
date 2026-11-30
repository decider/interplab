"""Torch-free toy handler for the GPU pool's tests and smoke (studygate/infra/gpu_pool_toy.py). Flat host code: no
kit imports, no work at import.

Kind ``pool_toy``: args ``{"units": [{"unit_id", "part", "sleep_s", "fail"}]}``. For each unit in turn it sleeps
``sleep_s``, then writes the unit's result ``<part>.json`` at once (each write is atomic, so the pool can fetch a
unit's file the moment it exists). ``fail``: ``"raise"`` raises at that unit (the order fails); ``"hang"`` waits there
until the stop file or the deadline (a stalled unit). Before each unit it checks the cut file ``STOP`` (a pool cancel)
and returns there, leaving the rest unrun; a unit's sleep does not look at it (a long one is a host slow to cut).
``ran.log`` gets one line per finished unit.
"""
import os
import time


def pool_toy(order, ctx):
    for u in order["args"]["units"]:
        if os.path.exists(os.path.join(ctx.out_dir, "STOP")):
            return
        fail = u.get("fail")
        if fail == "raise":
            raise RuntimeError(f"planted failure at unit {u['unit_id']}")
        if fail == "hang":
            stopped = getattr(ctx, "stopped", lambda: False)
            while ctx.time_left() > 0 and not stopped():
                time.sleep(0.05)
            return
        time.sleep(float(u.get("sleep_s", 0.05)))
        ctx.write(f"{u['part']}.json", dict(unit_id=u["unit_id"], worker=ctx.run_id, order_id=order["order_id"]))
        with open(os.path.join(ctx.out_dir, "ran.log"), "a") as fh:
            fh.write(u["unit_id"] + "\n")


HANDLERS = {"pool_toy": pool_toy}
