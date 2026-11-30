"""Neuron analysis over arrays: rows are items (texts, episodes), columns are neurons.

- ``auc_columns(a, b)``: per-neuron AUC, P(a > b) + 0.5 P(a = b); the same number as ``common.stats.auc`` column by
  column, computed with ranks so many columns take one pass each.
- ``rank_separating(a, b, names)``: neurons ordered by how well they separate condition a from b.
- ``shuffle_null(a, b, n, seed)``: the best |AUC - 0.5| over all neurons when condition labels are shuffled; the
  selection is redone each time, so it is the right null for "the top neuron separates the conditions".
- ``top_attribution(scores, names)``: neurons by mean absolute attribution score.
- ``HeldOut(X, groups, folds, mode, k)``: the held-out within-group score (``standardize``: z-score inside the group; ``center``: subtract the group mean), its AUC over pairs inside a group (``within_group_auc``) and its label-shuffle test (``perm_test``).
- ``cross_group_score``, ``word_features``, ``paired_auc_bootstrap``: the across-task pass, the word baseline and the
  neuron-minus-word bootstrap over runs.
"""
from __future__ import annotations

import numpy as np


def _ranks(x):
    """Average ranks (1-based) down each column, ties shared."""
    n, k = x.shape
    order = np.argsort(x, axis=0, kind="mergesort")
    xs = np.take_along_axis(x, order, axis=0)
    ranks = np.empty(x.shape, dtype=float)
    for j in range(k):
        _, start, counts = np.unique(xs[:, j], return_index=True, return_counts=True)
        ranks[order[:, j], j] = np.repeat(start + (counts + 1) / 2.0, counts)
    return ranks


def auc_columns(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    na, nb = len(a), len(b)
    if not na or not nb:
        return np.full(a.shape[1], np.nan)
    r = _ranks(np.vstack([a, b]))
    return (r[:na].sum(0) - na * (na + 1) / 2.0) / (na * nb)


def rank_separating(a, b, names=None, top=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    auc = auc_columns(a, b)
    names = list(names) if names is not None else [str(i) for i in range(a.shape[1])]
    ma, mb = a.mean(0), b.mean(0)
    pooled = ((a.var(0, ddof=1) if len(a) > 1 else 0) * (len(a) - 1) +
              (b.var(0, ddof=1) if len(b) > 1 else 0) * (len(b) - 1)) / max(len(a) + len(b) - 2, 1)
    sd = np.sqrt(pooled)
    d = np.where(sd > 0, (ma - mb) / np.where(sd > 0, sd, 1.0), 0.0)
    order = np.argsort(-np.abs(auc - 0.5), kind="mergesort")
    rows = [dict(neuron=names[j], auc=float(auc[j]), mean_a=float(ma[j]), mean_b=float(mb[j]), d=float(d[j]))
            for j in order]
    return rows[:top] if top else rows


def shuffle_null(a, b, n=1000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.vstack([a, b])
    na = len(a)
    obs = float(np.max(np.abs(auc_columns(a, b) - 0.5)))
    g = np.random.default_rng(seed)
    null = np.empty(int(n))
    for i in range(int(n)):
        p = g.permutation(len(x))
        null[i] = np.max(np.abs(auc_columns(x[p[:na]], x[p[na:]]) - 0.5))
    return dict(observed=obs, p=float((1 + (null >= obs - 1e-12).sum()) / (n + 1)),
                null_q50=float(np.quantile(null, 0.5)), null_q95=float(np.quantile(null, 0.95)), n=int(n), seed=seed)


def top_attribution(scores, names=None, top=20):
    s = np.abs(np.asarray(scores, float)).mean(0)
    names = list(names) if names is not None else [str(i) for i in range(len(s))]
    order = np.argsort(-s, kind="mergesort")[:top]
    return [dict(neuron=names[j], mean_abs=float(s[j])) for j in order]


# ------------------------------------------------------------------------------------------------ held-out scores
# Two designs (task as the group, fork point as the group) share one held-out score: choose the k neurons that best
# separate the labels on every fold but one, score the held-out items on them, and read an AUC over label pairs inside
# one group only. Running sums keep a label shuffle cheap: per draw one [folds x items] @ [items x neurons] product
# (center) or one [groups x items] product (standardize), then one top-k per fold.
def _codes(keys):
    return np.unique(np.asarray([str(k) for k in keys]), return_inverse=True)[1]


def within_group_auc(scores, labels, groups):
    """AUC over (label true, label false) pairs inside the same group only, pooled over groups (each pair once). Returns
    (auc, n_pairs); auc is None without a pair. Uses ``common.stats.auc`` per group."""
    from interplab.common import stats as ST
    s, y, g = np.asarray(scores, float), np.asarray(labels, bool), _codes(groups)
    num = den = 0.0
    for c in np.unique(g):
        m = g == c
        pos, neg = s[m & y], s[m & ~y]
        if len(pos) and len(neg):
            num += ST.auc(pos, neg) * len(pos) * len(neg)
            den += len(pos) * len(neg)
    return (float(num / den) if den else None), int(den)


def _sd_inv(var):
    sd = np.sqrt(np.maximum(var, 0))
    return np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 0.0)


def _top(d, k):
    k = min(int(k), len(d))
    return np.argpartition(-np.abs(d), k - 1)[:k]


class HeldOut:
    """The held-out within-group score over ``X`` [items, neurons] (float32), with ``groups`` and ``folds`` (one key per
    item; one fold is left out at a time). Labels are given per call, so a shuffle reuses the sums. ``mode``:

    - ``"standardize"``: on the training items, z = (x - group mean) / group SD per neuron (ddof 1); the
      difference is mean z of positives minus mean z of negatives, pooled over groups; the held-out item is
      standardized with its group's training mean and SD.
    - ``"center"``: x is centered inside its group over all its items first (no labels used); each fold must hold
      whole groups. On the training items the centered x is divided by the pooled within-group SD (sum of squares over
      the sum of n_g - 1); the difference is the weighted mean over groups of (mean positive - mean negative), weight
      n_pos n_neg / (n_pos + n_neg).

    The ``k`` neurons with the largest |difference| are kept; a held-out item's score is the mean of its standardized
    values over them, each signed by its difference. A zero SD counts as no signal (z = 0)."""

    def __init__(self, X, groups, folds, mode, k=100, copy=True):
        """``copy=False`` uses a float32 ``X`` in place (center mode then centers it): for 1.64 million neurons on a
        few hundred items, a second copy is gigabytes."""
        if mode not in ("standardize", "center"):
            raise ValueError(f"mode {mode!r}")
        self.X = np.array(X, np.float32) if copy or np.asarray(X).dtype != np.float32 else np.asarray(X)
        self.g, self.f = _codes(groups), _codes(folds)
        self.mode, self.k = mode, int(k)
        self.N, self.M = self.X.shape
        self.G, self.F = int(self.g.max()) + 1, int(self.f.max()) + 1
        self.fold_items = [np.flatnonzero(self.f == j) for j in range(self.F)]
        self.fold_groups = [np.unique(self.g[it]) for it in self.fold_items]
        if mode == "center":
            for j, gs in enumerate(self.fold_groups):
                for c in gs:
                    if not np.all(self.f[self.g == c] == j):
                        raise ValueError("center mode needs every group inside one fold (leave whole points out)")
            for c in range(self.G):
                m = self.g == c
                self.X[m] -= self.X[m].mean(0)
            self.ss_fold = np.stack([(self.X[it].astype(np.float64) ** 2).sum(0) for it in self.fold_items])
            self.ss_tot = self.ss_fold.sum(0)
        else:
            self.n_g = np.bincount(self.g, minlength=self.G).astype(float)
            self.s1 = np.stack([self.X[self.g == c].sum(0, dtype=np.float64) for c in range(self.G)])
            self.s2 = np.stack([(self.X[self.g == c].astype(np.float64) ** 2).sum(0) for c in range(self.G)])

    def scores(self, y, k=None, selected=False):
        """Held-out scores of every item for labels ``y`` (NaN where a fold has no training signal); with
        ``selected``, also the chosen neurons and signs per fold."""
        y = np.asarray(y, bool)
        k = int(k or self.k)
        out, chosen = np.full(self.N, np.nan), []
        if self.mode == "center":
            coef, w = np.zeros(self.N, np.float32), np.zeros(self.G)
            for c in range(self.G):
                m = self.g == c
                nb, ng = int((m & y).sum()), int((m & ~y).sum())
                if nb and ng:
                    w[c] = nb * ng / (nb + ng)
                    coef[m & y], coef[m & ~y] = w[c] / nb, -w[c] / ng
            C = np.zeros((self.F, self.N), np.float32)
            for j, it in enumerate(self.fold_items):
                C[j, it] = coef[it]
            per_fold = (C @ self.X).astype(np.float64)        # [F, M]: per fold, sum over its groups of w (mean diff)
            tot = per_fold.sum(0)
            for j, it in enumerate(self.fold_items):
                W = w.sum() - w[self.fold_groups[j]].sum()
                dof = (self.N - len(it)) - (self.G - len(self.fold_groups[j]))
                if W <= 0 or dof <= 0:
                    continue
                inv = _sd_inv((self.ss_tot - self.ss_fold[j]) / dof)
                d = (tot - per_fold[j]) / W * inv
                top = _top(d, k)
                sg = np.sign(d[top])
                out[it] = (self.X[it][:, top] * inv[top] * sg).mean(1)
                if selected:
                    chosen.append(dict(fold=j, neurons=top.tolist(), signs=sg.tolist()))
            return (out, chosen) if selected else out
        L = np.stack([self.X[(self.g == c) & y].sum(0, dtype=np.float64) for c in range(self.G)])   # [G, M]
        nL = np.array([((self.g == c) & y).sum() for c in range(self.G)], float)
        NL, NH = float(y.sum()), float((~y).sum())
        for j, it in enumerate(self.fold_items):
            n, nLj = self.n_g.copy(), nL.copy()
            s1, s2, Lj = {}, {}, {}
            nl, nh = NL, NH
            for c in self.fold_groups[j]:
                s1[c], s2[c], Lj[c] = self.s1[c].copy(), self.s2[c].copy(), L[c].copy()
            for i in it:
                c, x = self.g[i], self.X[i].astype(np.float64)
                n[c] -= 1
                s1[c] -= x
                s2[c] -= x * x
                if y[i]:
                    Lj[c] -= x
                    nLj[c] -= 1
                    nl -= 1
                else:
                    nh -= 1
            if nl <= 0 or nh <= 0:
                continue
            d = np.zeros(self.M)
            mean, inv = {}, {}
            for c in range(self.G):
                if n[c] < 2:
                    continue
                a1, a2, lc = (s1[c], s2[c], Lj[c]) if c in s1 else (self.s1[c], self.s2[c], L[c])
                mean[c] = a1 / n[c]
                inv[c] = _sd_inv((a2 - n[c] * mean[c] ** 2) / (n[c] - 1))
                d += (lc - nLj[c] * mean[c]) * inv[c]
            d *= 1.0 / nl + 1.0 / nh      # mean z(pos) - mean z(neg): inside a group the negatives' z sum is minus the positives'
            top = _top(d, k)
            sg = np.sign(d[top])
            for i in it:
                c = self.g[i]
                if c in mean:
                    out[i] = ((self.X[i][top] - mean[c][top]) * inv[c][top] * sg).mean()
            if selected:
                chosen.append(dict(fold=j, neurons=top.tolist(), signs=sg.tolist()))
        return (out, chosen) if selected else out

    def auc(self, y, k=None):
        return within_group_auc(self.scores(y, k), y, self.g)

    def perm_test(self, y, n, seed, strata=None, k=None, log=None):
        """One-sided label-shuffle test of the held-out within-group AUC. Labels are shuffled inside each stratum
        (default: the groups), counts kept; the neuron choice is redone in every draw. p = (1 + draws at or above the
        observed AUC) / (1 + n)."""
        y = np.asarray(y, bool)
        st = self.g if strata is None else _codes(strata)
        obs, pairs = self.auc(y, k)
        rng = np.random.default_rng(seed)
        idx = [np.flatnonzero(st == c) for c in np.unique(st)]
        null = np.empty(int(n))
        for b in range(int(n)):
            yb = y.copy()
            for ii in idx:
                yb[ii] = y[ii][rng.permutation(len(ii))]
            a, _ = self.auc(yb, k)
            null[b] = np.nan if a is None else a
            if log and (b + 1) % 100 == 0:
                log(f"shuffle {b + 1}/{n}")
        ok = null[~np.isnan(null)]
        p = None if obs is None else float((1 + (ok >= obs - 1e-12).sum()) / (1 + int(n)))
        return dict(auc=obs, n_pairs=pairs, p=p, n_draws=int(n), seed=seed,
                    null_q50=float(np.quantile(ok, 0.5)) if len(ok) else None,
                    null_q95=float(np.quantile(ok, 0.95)) if len(ok) else None)


def cross_group_score(X, y, groups, train_group, k=100):
    """The across-task pass: choose the k neurons on one group (z inside it), then score every other group's items
    standardized with their own group's mean and SD. Returns scores (NaN on the training group)."""
    X, y, g = np.asarray(X, np.float64), np.asarray(y, bool), np.asarray([str(v) for v in groups])
    tr = g == str(train_group)

    def z(A):
        return (A - A.mean(0)) * _sd_inv(A.var(0, ddof=1))
    Z = z(X[tr])
    d = Z[y[tr]].mean(0) - Z[~y[tr]].mean(0)
    top = _top(d, k)
    out = np.full(len(X), np.nan)
    for c in np.unique(g[~tr]):
        m = g == c
        out[m] = (z(X[m])[:, top] * np.sign(d[top])).mean(1)
    return out


def word_features(texts, min_count=2):
    """Word and word-pair counts of each text (lowercase ``\\w+`` words); a term is kept when it appears in at least
    ``min_count`` texts. Returns (matrix [texts, terms] float32, terms). numpy and re only."""
    import re
    docs = []
    for t in texts:
        w = re.findall(r"\w+", str(t).lower())
        docs.append(w + [a + " " + b for a, b in zip(w, w[1:])])
    df = {}
    for d in docs:
        for term in set(d):
            df[term] = df.get(term, 0) + 1
    terms = sorted(t for t, c in df.items() if c >= min_count)
    col = {t: j for j, t in enumerate(terms)}
    M = np.zeros((len(docs), max(len(terms), 1)), np.float32)
    for i, d in enumerate(docs):
        for term in d:
            j = col.get(term)
            if j is not None:
                M[i, j] += 1
    return M, terms


def paired_auc_bootstrap(sa, sb, labels, groups, clusters, n, seed):
    """Paired bootstrap over clusters (for example runs) of within-group AUC(sa) minus AUC(sb), the held-out scores fixed:
    clusters are drawn with replacement with all their items, each drawn copy's groups kept apart. Returns {diff, lo,
    hi} (95% percentile interval), n and seed."""
    sa, sb, y = np.asarray(sa, float), np.asarray(sb, float), np.asarray(labels, bool)
    g, cl = np.asarray([str(v) for v in groups]), np.asarray([str(v) for v in clusters])
    obs = within_group_auc(sa, y, g)[0] - within_group_auc(sb, y, g)[0]
    ids = np.unique(cl)
    at = {c: np.flatnonzero(cl == c) for c in ids}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(n)):
        pick = rng.choice(ids, len(ids), replace=True)
        ii = np.concatenate([at[c] for c in pick])
        gg = np.concatenate([np.char.add(g[at[c]], f"#{r}") for r, c in enumerate(pick)])
        a, _ = within_group_auc(sa[ii], y[ii], gg)
        b, _ = within_group_auc(sb[ii], y[ii], gg)
        if a is not None and b is not None:
            out.append(a - b)
    return dict(diff=float(obs), lo=float(np.percentile(out, 2.5)) if out else None,
                hi=float(np.percentile(out, 97.5)) if out else None, n=int(n), seed=seed)
