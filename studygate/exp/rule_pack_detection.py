"""The optional ``detection`` rule pack. Off by default; turn it on in ``study.json``:

    "rule_packs": ["detection"]

It is for studies that train or fine-tune models and then try to detect something in them (a hidden behavior, for
example) with a readout or a monitor. These rules mean nothing for other studies, so they do not run unless asked for.

- ``twins_for_detection``: a study that claims ``detection`` needs a harmless twin arm, a base arm and identical text.
- ``no_monitor_reward``: a training op never uses a monitor as its reward, and training names a held-out monitor.

The spec fields they read (``claims``, arm ``role`` of ``twin`` or ``base``, ``controls``, evaluator ``monitor``, op
``reward``) exist for every study but are only checked by this pack.
"""
from studygate.exp import ops as O
from studygate.exp.rules import rule


@rule("twins_for_detection", "a detection claim needs twin and base arms on identical text",
      "'was fine-tuned' read as the thing you wanted to detect when no harmless twin (same recipe and data size) is "
      "compared", pack="detection")
def _twins(s, ctx):
    if "detection" not in s.claims:
        return
    roles = {a.role for a in s.arms}
    if "twin" not in roles:
        yield "a detection claim needs a harmless twin arm (same generator, recipe and data size)"
    if "base" not in roles:
        yield "a detection claim needs the base model as an arm"
    if not s.controls.identical_text:
        yield "a detection claim needs controls.identical_text: true (twins and base read the same text)"


@rule("no_monitor_reward", "no training op uses a monitor as reward; training names a held-out monitor",
      "a monitor that the model is trained against can no longer show what the model does on its own",
      pack="detection")
def _monitor(s, ctx):
    train = [o for o in s.ops if o.op in O.OPS and O.OPS[o.op].trains]
    for o in train:
        for r in o.reward:
            e = s.evaluator(r)
            if e is None or e.monitor:
                yield f"op {o.name!r} trains on {r!r}, which is a monitor or undeclared"
        for r in o.reward:
            if s.controls.held_out_monitor == r:
                yield f"op {o.name!r} trains on the held-out monitor {r!r}"
    if train:
        hm = s.controls.held_out_monitor
        if not hm or not (s.evaluator(hm) and s.evaluator(hm).monitor):
            yield "a training study names a held-out monitor (controls.held_out_monitor, an evaluator with " \
                  "monitor: true) that training never uses"
