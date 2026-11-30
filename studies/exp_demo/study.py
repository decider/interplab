"""exp_demo: the smallest complete study (two waves, one operation, one analysis). Copy it to start a new study.

The question: do some layer-1 neurons fire differently on lists of numbers than on plain sentences, on texts they were
not chosen on? Half of each arm's texts pick the neuron (wave 0, the "fit" texts). The other half test it (wave 1,
the "held-out" texts).

Why the split matters. With a handful of texts and many neurons, SOME neuron always separates the two arms on the
texts it was picked on. So that number (``fit_auc_gap``) is kept as exploratory and is never evidence. The primary
measure is the same neuron's score on texts it never saw, and the bar on it can fail: by chance alone a neuron
reaches it about 1 time in 100 (``shuffle_p`` measures that on the study's own data).
"""
import numpy as np

from studygate.exp.analysis import neurons as N
from studygate.exp.experiment import Experiment

SPLITS = ("fit", "heldout")          # wave 0 records the fit texts, wave 1 the held-out texts


class Study(Experiment):
    def next_units(self, done):
        waves = len(done.raw.waves())
        if waves >= len(SPLITS):          # the locked wave rule: two waves, then stop
            return []
        op = self.spec.op_use("capture")
        units = []
        for arm in self.spec.arms:
            for i, text in enumerate(arm.params["texts"]):
                if i % 2 == waves:        # even positions are fit texts, odd positions are held out
                    units.append(dict(unit_id=f"w{waves}_{arm.name}_{i}", op=op.op, arm=arm.name,
                                      args=dict(op.args, texts=[text])))
        return units

    def acts(self, data, split):
        """{arm: [n_texts, n_neurons]}: layer-1 activations (the largest value over a text's tokens) for one split."""
        wave, out = f"w{SPLITS.index(split)}_", {}
        for u in data.done():
            if u["status"] == "ok" and u["unit_id"].startswith(wave):
                out.setdefault(u["arm"], []).append(data.captures(u["unit_id"])["L1"][0])
        return {k: np.stack(v) for k, v in out.items()}

    @staticmethod
    def pick_and_score(fit_a, fit_b, held_a, held_b):
        """Pick the neuron that separates the fit texts most (the largest difference of arm means, in standard
        deviations), then score it on the held-out texts in the direction it was picked. Returns (neuron index, its
        AUC on the fit texts, its AUC on the held-out texts); an AUC is P(a text of arm a scores higher)."""
        gap = (fit_a.mean(0) - fit_b.mean(0)) / (np.concatenate([fit_a, fit_b]).std(0) + 1e-9)
        j = int(np.argmax(np.abs(gap)))
        fit = float(N.auc_columns(fit_a[:, [j]], fit_b[:, [j]])[0])
        held = float(N.auc_columns(held_a[:, [j]], held_b[:, [j]])[0])
        return (j, fit, held) if gap[j] >= 0 else (j, 1.0 - fit, 1.0 - held)

    def shuffle_null(self, fit, held, n=200):
        """The same pick-and-score with the arm labels shuffled inside each split: what chance alone gives."""
        rng = np.random.default_rng(self.spec.seeds["shuffle"])
        fx, hx = np.concatenate([fit["numbers"], fit["words"]]), np.concatenate([held["numbers"], held["words"]])
        nf, nh = len(fit["numbers"]), len(held["numbers"])
        out = []
        for _ in range(n):
            f, h = rng.permutation(len(fx)), rng.permutation(len(hx))
            out.append(self.pick_and_score(fx[f[:nf]], fx[f[nf:]], hx[h[:nh]], hx[h[nh:]])[2])
        return np.asarray(out)

    def analyze(self, data):
        fit, held = self.acts(data, "fit"), self.acts(data, "heldout")
        widths = [v for v in data.scores("width").values() if v is not None]
        if not all(arm in split for split in (fit, held) for arm in ("numbers", "words")):
            # Analysis also runs on partial data (the smoke test runs a few units of wave 0 only): say so, never guess.
            return dict(measures=dict(heldout_auc=None, fit_auc_gap=None, shuffle_p=None,
                                      n_neurons=widths[0] if widths else None),
                        note="not every arm has both its fit and its held-out texts yet")
        j, fit_auc, held_auc = self.pick_and_score(fit["numbers"], fit["words"], held["numbers"], held["words"])
        null = self.shuffle_null(fit, held)
        return dict(measures=dict(heldout_auc=held_auc, fit_auc_gap=abs(fit_auc - 0.5),
                                  shuffle_p=float((null >= held_auc).mean()),
                                  n_neurons=widths[0] if widths else None),
                    top_neuron=dict(layer=1, neuron=j, fit_auc=fit_auc, heldout_auc=held_auc),
                    null=dict(n=len(null), mean=float(null.mean()), p95=float(np.quantile(null, 0.95))))
