"""Neuron analysis over arrays: rows are items (texts, episodes), columns are neurons.

- ``auc_columns(a, b)``: per-neuron AUC, P(a > b) + 0.5 P(a = b); the same number as ``common.stats.auc`` column by
  column, computed with ranks so many columns take one pass each.
- ``rank_separating(a, b, names)``: neurons ordered by how well they separate condition a from b.
- ``shuffle_null(a, b, n, seed)``: the best |AUC - 0.5| over all neurons when condition labels are shuffled; the
  selection is redone each time, so it is the right null for "the top neuron separates the conditions".
- ``top_attribution(scores, names)``: neurons by mean absolute attribution score.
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
