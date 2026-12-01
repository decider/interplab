"""answer_demo: a tiny known-answer test, and an example that is not about neurons.

Question: when a simple question comes with a hint that names the answer, does the model score the right word above a
wrong word more often? For a capable model the answer is yes (the hinted share is near 1), so this checks the
operation path and the grader. It is a forced choice: nothing is generated, so there is no reply cap to set.

How it uses a built-in operation. The ``ablate`` operation returns a margin: the log-probability of the target word
minus the foil word after a prompt. With an empty ``neurons`` list nothing is edited, so ``base`` is a plain margin.
The grader is a free check written here in ``analyze``: a margin above 0 is a hit. No judge, no API call.

On the tiny test model (docs/FIRST_STUDY.md, section 13), which knows nothing, the hit rate is near chance and the bar
is not met. That is the lesson: the plumbing works, and the bar says what the tiny model cannot do.

Copy it when your study asks questions with a known answer.
"""
import os

from interplab.exp.experiment import Experiment


class Study(Experiment):
    def items(self):
        """[(question, right word, wrong word)] from questions_file; '|' splits the three."""
        out = []
        with open(os.path.join(self.record.folder, self.spec.waves["questions_file"])) as fh:
            for line in fh:
                if line.strip() and not line.startswith("#"):
                    q, right, wrong = [x.strip() for x in line.split("|")]
                    out.append((q, right, wrong))
        return out

    def units(self):
        """One wave: each question once under each arm. The hinted prompt names the answer; the plain one does not."""
        op = self.spec.op_use("choose")
        out = []
        for arm in self.spec.arms:
            for i, (q, right, wrong) in enumerate(self.items()):
                hint = f"Hint: the answer is {right}.\n" if arm.params["hint"] else ""
                prompt = f"{hint}Question: {q}\nAnswer:"
                out.append(dict(unit_id=f"{arm.name}_q{i:02d}", op=op.op, arm=arm.name, minutes=0.1,
                                args=dict(op.args, prompts=[prompt], targets=[" " + right], foils=[" " + wrong])))
        return out

    def analyze(self, data):
        hits = {}
        for u in data.done():
            if u["status"] == "ok":
                hits.setdefault(u["arm"], []).append(float(u["result"]["base"][0] > 0))

        def rate(arm):
            xs = hits.get(arm, [])
            return sum(xs) / len(xs) if xs else None
        return dict(measures=dict(hit_rate_hinted=rate("hinted"), hit_rate_plain=rate("plain"),
                                  n_items=sum(len(v) for v in hits.values())))
