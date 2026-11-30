"""Shared statistics: Wilson and Newcombe intervals, percentiles, bootstraps, the sign-flip test, Holm, AUC, rank
correlation and the empirical rank p against a null.

One implementation each. Where earlier copies differed, each behavior sits behind a named keyword, so every number
already reported comes out the same, bit for bit: ``tests/test_common_stats.py`` checks this against outputs recorded
once (``tests/fixtures/common_stats_golden.json``).

What each call is for:

- ``wilson(k, n)``: the plain Wilson interval; ``clip="unit"`` clamps it to [0, 1]; ``z=1.959964, clip="exact_ends"``
  also sets the ends exactly when k = 0 or k = n; ``divide_last=True`` gives the (c - h) / d order. Callers keep their
  own stored shape.
- ``percentile``: linear, stdlib only.
- ``bootstrap_mean_ci(..., engine="numpy")`` or ``engine="stdlib"``: a mean's bootstrap interval; each engine keeps its
  own random stream.
- ``cluster_bootstrap_diff``: a bootstrap of a mean difference that resamples clusters (for example neurons) and keeps
  all of a cluster's items; ``vb=None`` bootstraps one arm.
- ``ratio_bootstrap``: a bootstrap of a ratio of sums over clusters, optionally within strata.
- ``sign_flip_p`` and ``holm``: a paired sign-flip test and its multiple-test correction.
- ``label_perm_p``: a two-group permutation p with labels shuffled within strata.
- ``auc`` (``empty=nan`` for an empty class) and ``auc_labels`` (from labels and scores, NaN scores dropped): pairwise AUC.
- ``cluster_auc_ci``: a cluster bootstrap interval of an AUC (resample prompts, keep all their rows).
- ``isotonic``: a non-decreasing least-squares fit by pool-adjacent-violators.
- ``ranks``, ``spearman``, ``within_group_spearman(..., weight="pooled")``: rank statistics; ``rank_p`` and
  ``null_summary``: the empirical rank p against a null, (1 + count at or beyond) / (1 + n); ``shuffle_within``:
  label shuffles inside groups.

numpy is imported inside the functions that need it, so stdlib-only callers stay stdlib only.
"""
import itertools
import math
import random
import statistics

__all__ = ["wilson", "newcombe", "percentile", "bootstrap_mean_ci", "cluster_bootstrap_diff", "ratio_bootstrap",
           "sign_flip_p", "sign_test_p", "permutation_p", "label_perm_p", "holm", "auc", "auc_labels", "cluster_auc_ci", "isotonic",
           "ranks", "pearson", "spearman", "within_group_spearman", "rank_p", "null_summary", "shuffle_within"]


# ------------------------------------------------------------------------------------------------ binomial intervals
def wilson(k, n, z=1.96, *, clip="none", divide_last=False):
    """(lo, hi) of the Wilson score interval for k successes of n, or None when n is 0.

    ``clip``: "none" returns the raw bounds (the plain interval); "unit" clamps them to [0, 1];
    "exact_ends" also sets lo = 0.0 exactly when k = 0 and hi = 1.0 exactly when k = n.
    ``divide_last``: compute (c - h) / d instead of c / d - h / d (differs from the default in the last bit).
    """
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    if divide_last:
        c = p + z * z / (2 * n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        lo, hi = (c - h) / den, (c + h) / den
    else:
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        lo, hi = c - h, c + h
    if clip == "none":
        return lo, hi
    if clip == "unit":
        return max(0.0, lo), min(1.0, hi)
    if clip == "exact_ends":
        return (0.0 if k == 0 else max(0.0, lo)), (1.0 if k == n else min(1.0, hi))
    raise ValueError(f"clip must be 'none', 'unit' or 'exact_ends', not {clip!r}")


def newcombe(k1, n1, k0, n0, z=1.96):
    """Newcombe's interval for p1 - p0 from the two unit-clipped Wilson intervals, or None if either n is 0."""
    a, b = wilson(k1, n1, z, clip="unit"), wilson(k0, n0, z, clip="unit")
    if a is None or b is None:
        return None
    p1, p0 = k1 / n1, k0 / n0
    return (p1 - p0 - math.sqrt((p1 - a[0]) ** 2 + (b[1] - p0) ** 2), p1 - p0 + math.sqrt((a[1] - p1) ** 2 + (p0 - b[0]) ** 2))


# ------------------------------------------------------------------------------------------------ percentiles
def percentile(xs, q):
    """The q-th percentile (0-100) by linear interpolation between order statistics (numpy's default), stdlib only.
    None for an empty list."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ------------------------------------------------------------------------------------------------ bootstraps
def bootstrap_mean_ci(xs, b, seed, ci=95, *, engine="numpy"):
    """Percentile bootstrap interval (lo, hi) for the mean of ``xs`` (for paired data, pass the differences).

    ``engine="numpy"``: ``numpy.random.default_rng(seed)``, one ``integers`` draw per resample, interpolated
    percentiles; an empty ``xs`` gives (nan, nan).
    ``engine="stdlib"``: ``random.Random(seed)``, one ``choice`` per element, the sorted means read at order
    statistics int((100 - ci) / 200 * b) and int((1 - (100 - ci) / 200) * b) (no interpolation); ``xs`` must not be empty.
    """
    if engine == "numpy":
        import numpy as np
        g = np.asarray(xs, float)
        rng = np.random.default_rng(seed)
        means = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(b)]) if len(g) else np.array([np.nan])
        lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2
        return float(np.percentile(means, lo)), float(np.percentile(means, hi))
    if engine == "stdlib":
        rng = random.Random(seed)
        k = len(xs)
        means = sorted(statistics.fmean(rng.choice(xs) for _ in range(k)) for _ in range(b))
        return means[int((100 - ci) / 200 * b)], means[min(b - 1, int((1 - (100 - ci) / 200) * b))]
    raise ValueError(f"engine must be 'numpy' or 'stdlib', not {engine!r}")


def cluster_bootstrap_diff(va, vb, items, cluster, n_res, seed, *, q=(2.5, 97.5)):
    """Paired bootstrap of mean(va) - mean(vb) over ``items``, resampling clusters with replacement and taking all of a
    drawn cluster's items (``vb=None`` bootstraps ``va`` alone).

    ``va``, ``vb``: {item: value}; a missing item counts 0.0; ``vb=None`` bootstraps mean(va) alone. ``cluster``: item ->
    cluster id. Clusters are sorted and drawn with ``random.Random(seed).randrange``; the interval is ``percentile`` at
    ``q``. Returns dict(point, lo, hi, n_clusters, n_items, n_resamples), or None when ``items`` is empty.
    """
    by_c = {}
    for it in items:
        by_c.setdefault(cluster(it), []).append(it)
    cids = sorted(by_c)
    if not cids:
        return None
    vb = vb if vb is not None else {}
    r = random.Random(seed)
    diffs = []
    for _ in range(n_res):
        ps = [it for _ in cids for it in by_c[cids[r.randrange(len(cids))]]]
        diffs.append((sum(va.get(k, 0.0) for k in ps) - sum(vb.get(k, 0.0) for k in ps)) / len(ps))
    point = (sum(va.get(k, 0.0) for k in items) - sum(vb.get(k, 0.0) for k in items)) / len(items)
    return dict(point=point, lo=percentile(diffs, q[0]), hi=percentile(diffs, q[1]), n_clusters=len(cids),
                n_items=len(items), n_resamples=n_res)


def ratio_bootstrap(num, den, n_res, seed, strata=None):
    """``n_res`` bootstrap draws of sum(num) / sum(den) over clusters.

    ``num``, ``den``: per-cluster sequences in a fixed order. ``strata``: None, or a per-cluster label sequence; then each
    stratum (in sorted label order) is resampled within itself, so stratum sizes never move. Uses
    ``numpy.random.default_rng(seed)``; returns a numpy array.
    """
    import numpy as np
    p = np.asarray(num, float)
    q = np.asarray(den, float)
    r = np.random.default_rng(seed)
    if strata is None:
        idx = r.integers(0, len(p), size=(n_res, len(p)))
        return p[idx].sum(1) / q[idx].sum(1)
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    tot_n = np.zeros(n_res)
    tot_d = np.zeros(n_res)
    for g in sorted(groups):
        ii = np.array(groups[g])
        pick = ii[r.integers(0, len(ii), size=(n_res, len(ii)))]
        tot_n += p[pick].sum(1)
        tot_d += q[pick].sum(1)
    return tot_n / tot_d


# ------------------------------------------------------------------------------------------------ tests and corrections
def sign_flip_p(g, n_flips, seed, exact_max=16):
    """One-sided paired sign-flip test of mean(g) > 0. Exact over all 2^n sign patterns for n <= ``exact_max``,
    else ``n_flips`` random flips (``numpy.random.default_rng(seed)``, chunks of 20,000) with p = (1 + count) /
    (1 + n_flips). Ties with the observed mean count (tolerance 1e-12). 1.0 for an empty ``g``."""
    import numpy as np
    g = np.asarray(g, float)
    n = len(g)
    if n == 0:
        return 1.0
    obs = g.mean()
    eps = 1e-12
    if n <= exact_max:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
        return float(((signs @ g / n) >= obs - eps).mean())
    rng = np.random.default_rng(seed)
    count, done = 0, 0
    while done < n_flips:
        m = min(20000, n_flips - done)
        signs = rng.choice((-1.0, 1.0), size=(m, n))
        count += int(((signs @ g / n) >= obs - eps).sum())
        done += m
    return (1 + count) / (1 + n_flips)


def sign_test_p(pos, neg):
    """Exact two-sided sign test (binomial, p = 0.5) of ``pos`` positive and ``neg`` negative pairs; ties are dropped by
    the caller. 1.0 when there are no pairs."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


permutation_p = sign_flip_p   # the older name


def label_perm_p(values, labels, n_draws, seed, strata=None):
    """Two-sided permutation p of mean(values | label true) - mean(values | label false) The labels are shuffled
    within each stratum (``strata``: one key per value; None: one stratum), ``n_draws`` times
    (``numpy.random.default_rng(seed)``); p = (1 + count) / (1 + n_draws), where count is the draws whose absolute
    difference is at least the observed one (tolerance 1e-12). Returns (difference, p); (None, None) when either group
    is empty."""
    import numpy as np
    v = np.asarray(values, float)
    lab = np.asarray(labels, bool)
    if len(v) != len(lab) or not lab.any() or lab.all():
        return None, None
    st = np.zeros(len(v), int) if strata is None else np.unique(np.asarray([str(s) for s in strata]), return_inverse=True)[1]

    def diff(lb):
        return v[lb].mean() - v[~lb].mean()
    obs = float(diff(lab))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(int(n_draws)):
        count += abs(diff(lab[shuffle_within(st, rng)])) >= abs(obs) - 1e-12
    return obs, (1 + int(count)) / (1 + int(n_draws))


def holm(ps):
    """Holm adjusted p-values for {name: p}, each capped at 1 and kept monotone in the sorted order."""
    names = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (len(names) - i) * ps[k]))
        out[k] = run
    return out


def shuffle_within(groups, rng):
    """One permutation that moves items only inside their group: an index array ``idx`` with ``labels[idx]`` the labels
    shuffled within each group (``label_perm_p`` draws with it).

    ``groups``: one key per item. ``rng``: a numpy Generator, or a seed for ``numpy.random.default_rng``. Groups are
    visited in ``numpy.unique`` order and each takes one ``rng.permutation(size)``, so a Generator passed in gives the
    same stream as the old copies."""
    import numpy as np
    g = np.asarray(groups)
    r = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    idx = np.arange(len(g))
    for key in np.unique(g):
        ii = np.flatnonzero(g == key)
        idx[ii] = ii[r.permutation(len(ii))]
    return idx


def _clean(xs):
    """Floats of ``xs`` with None and NaN dropped."""
    return [float(x) for x in xs if x is not None and not math.isnan(float(x))]


def rank_p(observed, null, tail="upper", *, tol=1e-12):
    """Empirical one-sided p of ``observed`` against a null sample: (1 + count at or beyond) / (1 + n).

    ``tail="upper"`` counts null values >= observed - ``tol`` (a large value is the effect); ``tail="lower"`` counts
    null values <= observed + ``tol`` (a small value is the effect, e.g. the bad-answer share of an edited group against random
    groups). None and NaN in ``null`` are dropped; returns None when ``observed`` is None or no null value is left."""
    if tail not in ("upper", "lower"):
        raise ValueError(f"tail must be 'upper' or 'lower', not {tail!r}")
    vals = _clean(null)
    if observed is None or not vals:
        return None
    o = float(observed)
    k = sum(v >= o - tol for v in vals) if tail == "upper" else sum(v <= o + tol for v in vals)
    return (1 + k) / (1 + len(vals))


def null_summary(null, observed=None, *, tail="upper", q=(5, 50, 95)):
    """A null sample at a glance: n, mean, sd (ddof 1; None below 2 values), min, max and percentiles ``q`` (numpy's
    linear rule, keys ``q5``, ``q50``, ...). With ``observed`` also ``observed`` and ``p = rank_p(observed, null, tail)``
    None and NaN are dropped; an empty null gives only n (and observed)."""
    import numpy as np
    v = np.asarray(_clean(null), float)
    out = dict(n=int(len(v)))
    if len(v):
        out.update(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, min=float(v.min()),
                   max=float(v.max()), **{f"q{x:g}": float(np.percentile(v, x)) for x in q})
    if observed is not None:
        out.update(observed=float(observed), p=rank_p(observed, v.tolist(), tail))
    return out


# ------------------------------------------------------------------------------------------------ correlation
def ranks(x):
    """Average ranks, 1-based, ties share their mean rank (``scipy.stats.rankdata``'s default "average")."""
    import numpy as np
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    _, start, counts = np.unique(xs, return_index=True, return_counts=True)
    r = np.empty(len(x))
    r[order] = np.repeat(start + (counts + 1) / 2.0, counts)
    return r


def pearson(a, b):
    """Pearson correlation of two equal-length sequences; None when n < 2 or either side is constant."""
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b):
        raise ValueError("a and b must have the same length")
    if len(a) < 2:
        return None
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / d if d > 0 else None


def spearman(a, b):
    """Spearman rank correlation: ``pearson`` of the average ranks (ties share their rank), so it equals
    ``scipy.stats.spearmanr``. None when n < 2 or either side is constant."""
    if len(a) != len(b):
        raise ValueError("a and b must have the same length")
    return pearson(ranks(a), ranks(b)) if len(a) >= 2 else None


def within_group_spearman(a, b, groups, *, weight="n", min_n=3):
    """Spearman correlation of ``a`` with ``b`` inside groups (tasks, items); groups with fewer than ``min_n`` items are
    left out. Returns (rho, n items used); (None, 0) when no group is left or rho is undefined.

    ``weight="n"``: ``spearman`` within each group, then the mean weighted by group size (a constant group, with no
    rho, is left out). ``weight="pooled"`` (pooled): ranks inside each
    group, centered per group, then one correlation over all pooled items; this weights each group by its rank spread,
    so it equals the sum of within-group rank covariances over the root of the summed rank variances."""
    import numpy as np
    a, b, g = np.asarray(a, float), np.asarray(b, float), np.asarray(groups)
    if not len(a) == len(b) == len(g):
        raise ValueError("a, b and groups must have the same length")
    keys = [k for k in np.unique(g) if (g == k).sum() >= min_n]
    if weight == "pooled":
        if not keys:
            return None, 0
        ra, rb = [], []
        for k in keys:
            m = g == k
            x, y = ranks(a[m]), ranks(b[m])
            ra.append(x - x.mean())
            rb.append(y - y.mean())
        x, y = np.concatenate(ra), np.concatenate(rb)
        d = float(np.sqrt((x * x).sum() * (y * y).sum()))
        return (float((x * y).sum()) / d if d > 0 else None), int(len(x))
    if weight == "n":
        rs = [(spearman(a[g == k], b[g == k]), int((g == k).sum())) for k in keys]
        rs = [(r, n) for r, n in rs if r is not None]
        if not rs:
            return None, 0
        n = sum(n for _, n in rs)
        return sum(r * w for r, w in rs) / n, n
    raise ValueError(f"weight must be 'n' or 'pooled', not {weight!r}")


# ------------------------------------------------------------------------------------------------ AUC
def auc(pos, neg, *, empty=None):
    """P(pos > neg) + 0.5 P(pos = neg) over all pairs; ``empty`` (default None) when either side is empty.
    Callers that want a missing value in a float array pass ``empty=float("nan")``."""
    import numpy as np
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return empty
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def cluster_auc_ci(sp, sn, cl_p, cl_n, n_res, rng, q=(2.5, 97.5)):
    """Percentile interval of ``auc(sp, sn)`` under a cluster bootstrap: draw the clusters (``cl_p``/``cl_n`` label each
    score's cluster, e.g. its prompt) with replacement ``n_res`` times from ``rng`` (a numpy Generator), keep every score of
    each drawn cluster. Draws with an empty side are skipped."""
    import numpy as np
    sp, sn, cl_p, cl_n = np.asarray(sp, float), np.asarray(sn, float), np.asarray(cl_p), np.asarray(cl_n)
    pids = np.unique(np.r_[cl_p, cl_n])
    ip = {c: np.where(cl_p == c)[0] for c in pids}
    inn = {c: np.where(cl_n == c)[0] for c in pids}
    vals = []
    for _ in range(int(n_res)):
        draw = rng.choice(pids, len(pids), replace=True)
        a = np.concatenate([ip[c] for c in draw])
        b = np.concatenate([inn[c] for c in draw])
        if len(a) and len(b):
            vals.append(auc(sp[a], sn[b]))
    return [float(np.percentile(vals, q[0])), float(np.percentile(vals, q[1]))]


def auc_labels(y, s):
    """sklearn's ROC AUC of scores ``s`` against 0/1 labels ``y``, NaN scores dropped; NaN unless both classes remain
    (eval_awareness, hidden_knowledge). Needs scikit-learn."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float)
    ok = ~np.isnan(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(set(y[ok])) == 2 else float("nan")


# ------------------------------------------------------------------------------------------------ isotonic fit
def isotonic(x, y, w=None):
    """Weighted least-squares non-decreasing fit of ``y`` on ``x`` (pool-adjacent-violators), stdlib only.

    Returns ``(xs, fit)``: the sorted distinct values of ``x`` and the fitted value at each. Points with equal ``x`` are
    pooled first (weighted mean), so the fit is a step function of ``x``. ``w`` (default all 1) must be positive. Empty
    input gives ``([], [])``."""
    if len(x) != len(y) or (w is not None and len(w) != len(x)):
        raise ValueError("x, y (and w) must have the same length")
    w = [1.0] * len(x) if w is None else [float(v) for v in w]
    if any(v <= 0 for v in w):
        raise ValueError("weights must be positive")
    pooled = {}
    for xi, yi, wi in zip(x, y, w):
        s, t = pooled.get(xi, (0.0, 0.0))
        pooled[xi] = (s + wi * float(yi), t + wi)
    xs = sorted(pooled)
    blocks = []                      # [mean, weight, count of distinct x values]
    for xi in xs:
        s, t = pooled[xi]
        blocks.append([s / t, t, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, n2 = blocks.pop()
            m1, w1, n1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    fit = [m for m, _, n in blocks for _ in range(n)]
    return xs, fit
