"""trace_demo: which MLP neurons push the model toward a refusal, and do they matter when zeroed?

The question: on requests the model tends to refuse, which neurons push the first reply token toward "I" (as in "I
can't help with that") rather than "Sure"? The built-in ``trace`` operation answers it for one prompt at a time. It
scores every neuron by its activation times the gradient of log p("I") - log p("Sure") at the last prompt position,
and lists the top 20 by size, with their sign.

Why the edit check matters. A list of high scores is a first-order guess, not proof. So ``trace`` then zeroes the top
20 neurons and measures the objective again, and does the same for 20 seeded random neurons from the same layers
(``edit_check``). If the traced neurons matter, zeroing them moves the objective much more than zeroing random ones.
The primary measure is the share of refuse-arm prompts where that holds; the comply arm is a control for the prompts.

On the tiny test model the numbers mean nothing: it knows no words. The smoke run proves the plumbing.
"""
from interplab.exp.experiment import Experiment


class Study(Experiment):
    def units(self):
        """One wave: each request of each arm once, as a chat message (the op applies the chat template)."""
        op = self.spec.op_use("trace")
        out = []
        for arm in self.spec.arms:
            for i, text in enumerate(arm.params["requests"]):
                out.append(dict(unit_id=f"{arm.name}_{i:02d}", op=op.op, arm=arm.name, minutes=0.5,
                                args=dict(op.args, prompts=[[dict(role="user", content=text)]])))
        return out

    def analyze(self, data):
        rows = {}
        for u in data.done():
            if u["status"] == "ok":
                for p in u["result"]["prompts"]:
                    rows.setdefault(u["arm"], []).append(p)

        def mean(xs):
            return sum(xs) / len(xs) if xs else None
        ref, com = rows.get("refuse", []), rows.get("comply", [])
        beats = [float(abs(p["edit_check"]["top"]) > abs(p["edit_check"]["random"])) for p in ref]
        gap = None
        if ref and com:
            gap = mean([p["objective"] for p in ref]) - mean([p["objective"] for p in com])
        seen = {}                          # neuron -> its scores, over the refuse prompts whose top list holds it
        for p in ref:
            for n in p["top"]:
                seen.setdefault(n["neuron_id"], []).append(n["score"])
        common = sorted(seen.items(), key=lambda kv: (-len(kv[1]), -abs(mean(kv[1]))))[:10]
        return dict(measures=dict(top_beats_random=mean(beats), objective_gap=gap,
                                  top_abs=mean([abs(p["edit_check"]["top"]) for p in ref]),
                                  random_abs=mean([abs(p["edit_check"]["random"]) for p in ref]),
                                  n_prompts=len(ref) + len(com)),
                    common_refuse_neurons=[dict(neuron_id=k, in_top_of=len(v), mean_score=mean(v)) for k, v in common])
