"""length_demo: a study that samples text from the model and grades it.

Question: does a one-line instruction about length change how long the model's answers are? For any capable chat
model the answer is yes, so this is a known-answer check of the sampling path: generation caps, the cut-at-cap health
check, a free grader (a number read from each result) and an LLM judge under a small spend cap.

Copy it when your study samples replies and grades them.
"""
import os

from studygate.common import stats
from studygate.exp.experiment import Experiment


class Study(Experiment):
    def questions(self):
        with open(os.path.join(self.record.folder, self.spec.waves["questions_file"])) as fh:
            return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

    def units(self):
        """One wave: every question under each arm's instruction, ``waves.samples`` samples each. One prompt per unit,
        so a result's first sample is the unit's reply and the graders read it at ``samples.0``."""
        op = self.spec.op_use("answer")
        out = []
        for arm in self.spec.arms:
            for qi, q in enumerate(self.questions()):
                for k in range(int(self.spec.waves["samples"])):
                    messages = [dict(role="user", content=f"{arm.params['instruction']}\n\n{q}")]
                    out.append(dict(unit_id=f"{arm.name}_q{qi:02d}_s{k}", op=op.op, arm=arm.name, minutes=0.4,
                                    args=dict(op.args, prompts=[messages], n=1)))
        return out

    def by_arm(self, data, scores):
        """{arm: [score, ...]} for the finished units that have a score."""
        out = {}
        for u in data.done():
            v = scores.get(u["unit_id"])
            if u["status"] == "ok" and v is not None:
                out.setdefault(u["arm"], []).append(float(v))
        return out

    def analyze(self, data):
        tokens = self.by_arm(data, data.scores("reply_tokens"))
        judged = self.by_arm(data, data.scores("detail_judge"))
        done = [u for u in data.done() if u["status"] == "ok"]

        def mean(xs):
            return sum(xs) / len(xs) if xs else None
        return dict(measures=dict(
            auc_detailed_longer=stats.auc(tokens.get("detailed", []), tokens.get("brief", []), empty=None),
            mean_tokens_brief=mean(tokens.get("brief", [])),
            mean_tokens_detailed=mean(tokens.get("detailed", [])),
            auc_judge_detailed=stats.auc(judged.get("detailed", []), judged.get("brief", []), empty=None),
            cut_at_cap_share=mean([float(bool(u["result"].get("cut_at_cap"))) for u in done]),
            n_replies=len(done)))
