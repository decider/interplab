"""Seeded random streams. Earlier draws depend on these exact seed strings: never change how a seed is built.

``rng(seed, *parts)`` gives one ``random.Random`` per purpose, so no stage's draws depend on another's order.
"""
import random


def rng(seed, *parts, int_seed=False):
    """``random.Random("<seed>:<part1>:<part2>...")``. ``int_seed`` writes the seed as ``int(seed)`` first,
    so ``"7"``, ``7`` and ``7.0`` share a stream; without it the seed is used as given."""
    s = int(seed) if int_seed else seed
    return random.Random(f"{s}:" + ":".join(str(p) for p in parts))


def plain_rng(seed):
    """``random.Random(int(seed))`` (plain integer seeds, for example a base seed plus a layer number)."""
    return random.Random(int(seed))
