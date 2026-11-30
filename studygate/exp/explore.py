"""Research after a run: exploratory analysis, follow-up studies and an interactive GPU.

- ``explore(study, name, fn)``: any function of the loader (``StudyData``); its output goes to the record's
  ``explore/<name>.json`` labelled exploratory, apart from ``results/analysis.json``. No validation, no lock: exploring
  saved data is never blocked.
- ``create_followup(parent_spec, new_id, op)``: a sibling study that inherits the parent's spec, adds one op and, by
  default, feeds it the parent's saved outputs (``followup_units``). It is a new confirmatory study, so it gets its own
  smoke, lock and caps.
- ``Interactive``: holds a pool GPU open for ad-hoc units under a spend cap and a time limit. Its results are
  exploratory and stay in the raw store's ``interactive/`` folder.
"""
from __future__ import annotations

import importlib
import json
import os
import runpy
import time

from studygate.common import io as cio
from studygate.exp.records import RawStore, Study


def explore(study, name, fn, raw=None):
    data = study if hasattr(study, "done") else Study.load(study, raw=raw)
    out = fn(data)
    if not isinstance(out, dict):
        out = {"value": out}
    spec = data.spec
    from studygate.exp.spec import spec_hash
    path = data.record.write_explore(name, dict(out, study=spec.id if spec else None, at=_now(),
                                                spec_hash=spec_hash(spec) if spec else None,
                                                note="exploratory: not pre-registered; never changes the primary"))
    return path, out


def load_fn(ref):
    """``module:function`` or ``path/to/script.py`` (which defines ``explore(data)``)."""
    if ref.endswith(".py"):
        return runpy.run_path(ref)["explore"]
    mod, _, name = ref.partition(":")
    return getattr(importlib.import_module(mod), name)


# ------------------------------------------------------------------------------------------------ follow-ups
def create_followup(parent_spec, new_id, op, extra=None):
    """Write ``<studies>/<new_id>/study.json`` with ``parent`` and the one added op. Returns its path."""
    pfolder = os.path.dirname(os.path.abspath(parent_spec))
    parent = cio.read_json(parent_spec)
    folder = os.path.join(os.path.dirname(pfolder), new_id)
    if os.path.exists(os.path.join(folder, "study.json")):
        raise SystemExit(f"{folder}/study.json exists already")
    os.makedirs(folder, exist_ok=True)
    op = dict(op)
    op.setdefault("reads", [o["name"] for o in parent.get("ops", [])][-1:])
    doc = dict(id=new_id, parent=parent["id"], ops=[op],
               about=f"follow-up of {parent['id']}: adds op {op['name']!r} on the parent's saved outputs")
    doc.update(extra or {})
    path = os.path.join(folder, "study.json")
    cio.write_json(path, doc)
    return path


def texts_of(result):
    """Texts a parent unit produced or read: generated samples, assistant turns of an episode, or its input texts."""
    if not result:
        return []
    if "samples" in result:
        return [s.get("text") or "" for s in result["samples"]]
    if "episode" in result:
        return [m.get("content") or "" for m in result["episode"]["messages"] if m["role"] == "assistant"]
    return list((result.get("echo") or {}).get("texts", []))


def followup_units(exp, done):
    """Default units of a follow-up: one unit of each added op per finished parent unit, with the parent's texts.
    A study overrides ``next_units`` to pick other inputs."""
    if done.sent():
        return []
    parent = Study.load(os.path.join(os.path.dirname(exp.record.folder), exp.spec.parent))
    own = cio.read_json(exp.record.spec_path).get("ops", [])
    units = []
    for op in own:
        for u in parent.done():
            if u["status"] != "ok":
                continue
            args = dict(op.get("args") or {})
            args.setdefault("texts", [t for t in texts_of(u["result"]) if t.strip()] or [" "])
            units.append(dict(unit_id=f"{u['unit_id']}.{op['name']}", op=op["op"], arm=u.get("arm"), args=args,
                              parent_unit=u["unit_id"]))
    return units


# ------------------------------------------------------------------------------------------------ interactive
class Interactive:
    """An open pool for ad-hoc units. ``send(op, args)`` blocks until the unit's result is back.

        with Interactive(raw_root, cfg, factory_or_backend, max_usd=5, max_minutes=60) as it:
            r = it.send("record", {"texts": [...], "layers": [3]})
    """

    def __init__(self, raw_root, compute, max_usd, max_minutes, log=print, now=time.time):
        self.raw = RawStore(os.path.join(raw_root, "interactive"))
        self.compute, self.max_usd, self.log, self.now = compute, float(max_usd), log, now
        self.deadline = now() + 60.0 * float(max_minutes)
        self.n = len(self.raw.waves())

    def left(self):
        return dict(usd=round(self.max_usd - self.compute.spent_usd(), 4), minutes=round((self.deadline - self.now())
                                                                                        / 60.0, 2))

    def send(self, op, args, arm=None):
        if self.now() >= self.deadline:
            raise RuntimeError("interactive time limit reached")
        if self.compute.spent_usd() >= self.max_usd:
            raise RuntimeError(f"interactive cap {self.max_usd:.2f} USD reached")
        uid = f"i{self.n:04d}"
        unit = dict(unit_id=uid, op=op, args=args, arm=arm, seed=self.n)
        self.raw.write_wave(self.n, [unit])
        self.n += 1
        self.compute.submit([unit], self.raw)
        return self.raw.result(uid)

    def close(self):
        return self.compute.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_units_stream(fh):
    """JSON lines {"op", "args"} from a stream (the interactive CLI)."""
    for line in fh:
        line = line.strip()
        if line:
            yield json.loads(line)
