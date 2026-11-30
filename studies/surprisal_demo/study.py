"""surprisal_demo: a study that brings its own operation.

Question: is a sentence with its words shuffled more surprising to the model than the sentence as written? For any
real language model the answer is yes, so this is a known-answer check of the whole path: a spec, an op of the
study's own, the smoke gate, the queue, the analysis and the report. Copy it when your study needs an op the kit
does not have.

Two pieces make the op:

- ``surprisal_ops.py`` (host side): the function, in ``EXP_OPS``.
- here (sandbox side): ``register_op`` says what the op is, and ``op_files`` ships the file to the GPU host.
"""
import os

from interplab.common import stats
from interplab.common.seeds import rng
from interplab.exp.experiment import Experiment
from interplab.exp.ops import OpSpec, register_op

register_op(OpSpec("surprisal", about="mean negative log-likelihood per token of each text (surprisal_ops.py)",
                   accepts=("texts",), requires=("texts",),
                   minutes_per_unit=lambda args: 0.05 + 0.002 * len(args.get("texts", ()))))


def shuffled(text, r):
    """The same words in a random order (a different order whenever the text has two different words)."""
    words = text.split()
    for _ in range(20):
        out = words[:]
        r.shuffle(out)
        if out != words:
            return " ".join(out)
    return " ".join(reversed(words))


class Study(Experiment):
    op_files = ("surprisal_ops.py",)

    def texts(self):
        """The sentences: one per line of the file the spec's ``waves.texts_file`` names, beside this file."""
        with open(os.path.join(self.record.folder, self.spec.waves["texts_file"])) as fh:
            return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

    def units(self):
        """One wave: the sentences in batches of ``waves.batch``, once as written and once shuffled. The shuffle is
        drawn from the spec's seed, so a rerun sends the same texts."""
        texts, batch = self.texts(), int(self.spec.waves["batch"])
        seed = self.spec.seeds["shuffle"]
        arms = {"original": texts,
                "shuffled": [shuffled(t, rng(seed, self.spec.id, i)) for i, t in enumerate(texts)]}
        out = []
        for arm in self.spec.arms:
            rows = arms[arm.name]
            for k in range(0, len(rows), batch):
                out.append(dict(unit_id=f"{arm.name}_{k // batch:03d}", op="surprisal", arm=arm.name,
                                args=dict(texts=rows[k:k + batch])))
        return out

    def nll(self, data):
        """{arm: [mean negative log-likelihood per text, in the order sent]} over the finished units."""
        out = {}
        for u in sorted(data.done(), key=lambda u: u["unit_id"]):
            if u["status"] == "ok":
                out.setdefault(u["arm"], []).extend(r["nll"] for r in u["result"]["rows"] if r["nll"] is not None)
        return out

    def analyze(self, data):
        v = self.nll(data)
        a, b = v.get("shuffled", []), v.get("original", [])
        n = min(len(a), len(b))
        gap = [x - y for x, y in zip(a[:n], b[:n])]       # the same sentence, shuffled minus as written
        return dict(measures=dict(
            auc_shuffled_higher=stats.auc(a, b, empty=None),
            mean_gap_nats=sum(gap) / n if n else None,
            share_pairs_higher=sum(g > 0 for g in gap) / n if n else None,
            n_texts=n))
