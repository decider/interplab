"""studygate/common/stats.py against outputs recorded once on small synthetic inputs (tests/fixtures/common_stats_golden.json).

Every comparison is exact (``==`` on floats, NaN equal to NaN): a change must not move a reported number.
"""
import json
import math
import os

import numpy as np
import pytest

from studygate.common import stats as S

G = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "common_stats_golden.json")))


def same(a, b):
    """Exact equality through lists, tuples and dicts, with NaN equal to NaN."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


def L(x):
    """Tuples and numpy arrays as lists, the way the golden JSON holds them."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [L(v) for v in x]
    if isinstance(x, dict):
        return {k: L(v) for k, v in x.items()}
    return x


KN = [tuple(kn) for kn in G["wilson_kn"]]


# ------------------------------------------------------------------------------------------------ Wilson
@pytest.mark.parametrize("k,n", KN)
def test_wilson_variants(k, n):
    w = G["wilson"][f"{k}/{n}"]
    raw = S.wilson(k, n)
    assert same(L(raw) if raw else [None, None], w["plain"])
    assert same(L(S.wilson(k, n, z=2.58)) if n else [None, None], w["plain_z258"])
    assert same(L(S.wilson(k, n, clip="unit")), w["unit"])
    assert same(L(S.wilson(k, n, z=2.58, clip="unit")), w["unit_z258"])
    p = S.wilson(k, n, z=1.959964, clip="exact_ends")
    assert same(None if p is None else dict(lo=p[0], hi=p[1]), w["exact_ends"])
    h = S.wilson(k, n, divide_last=True)
    assert same(L(h) if h else [math.nan, math.nan], w["divide_last"])


def test_wilson_rejects_unknown_clip():
    with pytest.raises(ValueError):
        S.wilson(1, 2, clip="clamp")


def test_newcombe():
    for key, want in G["newcombe"].items():
        args = [int(x) for x in key.split("-")]
        assert same(L(S.newcombe(*args)), want)
    assert S.newcombe(1, 0, 1, 2) is None


def test_percentile():
    pc = G["percentile"]
    assert same([S.percentile(pc["xs"], q) for q in pc["q"]], pc["out"])
    assert S.percentile([], 50) is None and same(S.percentile([4.0], 97.5), pc["one"])


# ------------------------------------------------------------------------------------------------ mean statistics
@pytest.mark.parametrize("name", sorted(G["gains"]))
def test_numpy_bootstrap_and_sign_flip(name):
    gs, want = G["gains"][name], G["numpy_stats"][name]
    assert same(L(S.bootstrap_mean_ci(gs, 500, 7)), want["bootstrap_ci"])
    if gs:
        assert same(L(S.bootstrap_mean_ci(gs, 300, 8, ci=90)), want["bootstrap_ci_90"])
    assert same(S.sign_flip_p(gs, 5000, 11), want["permutation_p"])
    assert same(S.sign_flip_p(gs, 3000, 12, exact_max=4), want["permutation_p_exact4"])
    assert S.permutation_p is S.sign_flip_p


def test_holm():
    for case in G["holm"]:
        assert same(S.holm(case["inp"]), case["out"])


@pytest.mark.parametrize("name", sorted(G["gains"]))
def test_stdlib_bootstrap(name):
    gs, want = G["gains"][name], G["stdlib_bootstrap"][name]
    if not gs:
        return
    assert same(L(S.bootstrap_mean_ci(gs, 400, 3, 95, engine="stdlib")), want)


def test_stdlib_bootstrap_ci90_and_bad_engine():
    assert same(L(S.bootstrap_mean_ci(G["gains"]["long"], 777, 4, 90, engine="stdlib")), G["stdlib_bootstrap_ci90"])
    with pytest.raises(ValueError):
        S.bootstrap_mean_ci([1.0], 10, 0, engine="scipy")


# ------------------------------------------------------------------------------------------------ cluster bootstraps
def test_cluster_bootstrap_diff():
    c = G["cluster_case"]
    poles = c["poles"]
    cluster = lambda k: k.rsplit(":", 1)[0]          # "L3/N7:pos" -> the neuron "L3/N7": both poles resample together
    r = S.cluster_bootstrap_diff(c["fa"], c["fb"], poles, cluster, 600, 9)
    want = G["cluster_diff"]
    assert same([r["point"], r["lo"], r["hi"], r["n_clusters"], r["n_items"]],
                [want["diff"], want["lo"], want["hi"], want["n_neurons"], want["n_poles"]])
    r2 = S.cluster_bootstrap_diff(c["fa"], {}, poles[:7], cluster, 300, 2)
    want2 = G["cluster_diff_missing"]
    assert same([r2["point"], r2["lo"], r2["hi"]], [want2["diff"], want2["lo"], want2["hi"]])
    assert S.cluster_bootstrap_diff({}, None, [], cluster, 10, 0) is None
    one_arm = S.cluster_bootstrap_diff(c["fa"], None, poles, cluster, 50, 1)
    assert one_arm["point"] == pytest.approx(sum(c["fa"].get(k, 0.0) for k in poles) / len(poles))


def test_ratio_bootstrap():
    bn = {k: tuple(v) for k, v in G["ratio_case"].items()}
    byn = {k: (v[0], v[2]) for k, v in bn.items()}
    ids = sorted(byn)
    num, den = [byn[i][0] for i in ids], [byn[i][1] for i in ids]
    assert same(S.ratio_bootstrap(num, den, 300, 4).tolist(), G["ratio"])
    strata = [k.split("/")[0] for k in ids]
    assert same(S.ratio_bootstrap(num, den, 300, 4, strata=strata).tolist(), G["ratio_strata"])


# ------------------------------------------------------------------------------------------------ AUC
@pytest.mark.parametrize("name", sorted(G["auc_cases"]))
def test_auc(name):
    p, n = G["auc_cases"][name]
    want = G["auc"][name]
    assert same(S.auc(p, n), want["plain"])
    assert same(S.auc(p, n, empty=float("nan")), want["nan_empty"])


@pytest.mark.parametrize("name", sorted(G["auc_labels_cases"]))
def test_auc_labels(name):
    y, s = G["auc_labels_cases"][name]
    assert same(S.auc_labels(y, s), G["auc_labels"][name])


def test_stats_imports_without_numpy():
    """The module itself is stdlib only: numpy is imported inside the functions that need it."""
    import subprocess
    import sys
    code = "import sys; import studygate.common.stats; sys.exit('numpy' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=os.path.join(os.path.dirname(__file__), "..")).returncode == 0


def test_label_perm_p():
    """Two-sided permutation test: labels shuffled within strata, a fixed seed gives a fixed p."""
    v = [0.9, 0.8, 1.0, 0.7, 0.1, 0.2, 0.0, 0.3]
    lab = [True] * 4 + [False] * 4
    d, p = S.label_perm_p(v, lab, 2000, 7)
    assert d == pytest.approx(0.7) and p < 0.05
    assert S.label_perm_p(v, lab, 2000, 7) == (d, p)
    # within strata: each stratum holds one class only, so no shuffle can change the difference: p = 1
    d2, p2 = S.label_perm_p(v, lab, 200, 7, strata=["a"] * 4 + ["b"] * 4)
    assert d2 == pytest.approx(0.7) and p2 == 1.0
    # no difference: a large p; an empty group: no answer
    assert S.label_perm_p([0.5] * 6, [True, False] * 3, 500, 1)[1] == 1.0
    assert S.label_perm_p([0.1, 0.2], [True, True], 10, 1) == (None, None)
