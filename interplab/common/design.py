"""Step design files: load ``design.json`` with its tiny-model relaxation, and its sha256.

A design file holds a step's fixed numbers and a ``tiny`` block: under ``INTERPLAB_TEST=1`` (or ``tiny=True``) that
block relaxes the design for the CPU smoke test The old per-step copies relaxed in three ways; each is a
value of ``relax``, and each study keeps the one it uses, so design dicts (and so their hashes) do not change.
"""
import copy
import json
import os

from interplab.host.nm_orders import sha256_file

RELAX = ("replace", "update", "merge", None)


def is_test():
    """True under ``INTERPLAB_TEST=1`` (CPU tests with the tiny model)."""
    return os.environ.get("INTERPLAB_TEST") == "1"


def deep_merge(base, new):
    """Merge ``new`` into ``base`` in place: nested dicts merge key by key, every other value replaces (deep-copied)."""
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_design(path, tiny=None, *, relax="merge", skip=("about",), mark_tiny=None):
    """The design dict from ``path``. ``tiny`` None means :func:`is_test`. Keys named in ``skip`` are never copied
    from the tiny block. ``relax`` picks how the tiny block applies:

    - ``"merge"`` (the usual choice): the block is required and merged one level at a time, so
      a nested dict keeps its other keys. The block is removed.
    - ``"replace"``: top-level keys are replaced by deep copies and ``tiny_applied`` is set True. The block may be
      missing; it is removed either way.
    - ``"update"``: the block is required and its top-level keys replace the design's. The block is removed.
    - ``None``: the file as stored, no relaxation.

    ``mark_tiny`` sets ``tiny_applied`` True when the block was applied. None means "replace" marks and the others do
    not; a caller may pass True with "merge".
    """
    if relax not in RELAX:
        raise ValueError(f"relax must be one of {RELAX}, got {relax!r}")
    with open(path) as f:
        d = json.load(f)
    if relax is None:
        return d
    tiny = is_test() if tiny is None else tiny
    if relax == "replace":
        if mark_tiny is False:
            raise ValueError('relax="replace" always sets tiny_applied')
        if tiny:
            for k, v in d.get("tiny", {}).items():
                if k not in skip:
                    d[k] = copy.deepcopy(v)
            d["tiny_applied"] = True
        d.pop("tiny", None)
        return d
    t = d.pop("tiny")
    if tiny:
        block = {k: v for k, v in t.items() if k not in skip}
        if relax == "update":
            d.update(block)
        else:
            deep_merge(d, block)
        if mark_tiny:
            d["tiny_applied"] = True
    return d


def design_sha256(path):
    """sha256 hex of the design file's bytes (results record it so a changed design is caught)."""
    return sha256_file(path)
