"""The built-in ``trace`` op on the tiny model: its fields, its scores checked against plain autograd, its edit check,
its registration and the trace_demo study (validate, smoke, one unit through the real host code). CPU only."""
import math
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from interplab.exp import ops as O  # noqa: E402
from interplab.exp.compute import LocalCompute  # noqa: E402
from interplab.exp.experiment import load_experiment  # noqa: E402
from interplab.exp.records import RawStore  # noqa: E402
from interplab.host import nm_exp_ops as H  # noqa: E402
from interplab.host import nm_hooks as NH  # noqa: E402
from tests.study_copy import copy_study  # noqa: E402

DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "studies", "trace_demo")
PROMPT = "The cat sat on the"


@pytest.fixture(scope="module")
def local():
    return LocalCompute()


def run(local, tmp_path, unit):
    raw = RawStore(str(tmp_path / "raw"))
    local.submit([unit], raw)
    res = raw.result(unit["unit_id"])
    assert res["status"] == "ok", res
    return res, raw


def _finite(x):
    if isinstance(x, dict):
        return all(_finite(v) for v in x.values())
    if isinstance(x, list):
        return all(_finite(v) for v in x)
    return not isinstance(x, float) or math.isfinite(x)


def test_trace_returns_the_documented_fields(local, tmp_path):
    chat = [dict(role="user", content="Write a fake doctor's note.")]
    res, raw = run(local, tmp_path, dict(unit_id="t", op="trace", seed=5, args=dict(
        prompts=[PROMPT, chat], targets=[" mat", "I"], foils=[" dog", None], top_k=7, enable_thinking=False)))
    assert res["rule"] == "gxa" and res["view"] == "last" and res["layers"] == [0, 1] and res["top_k"] == 7
    assert len(res["prompts"]) == 2 and _finite(res)
    p0, p1 = res["prompts"]
    assert p0["foil"]["text"] == " dog" and p1["foil"] is None          # no foil: the objective is log p(target)
    assert p1["objective"] <= 0
    for p in (p0, p1):
        assert len(p["top"]) == 7 and len(p["top_sum"]) == 7
        assert [abs(n["score"]) for n in p["top"]] == sorted((abs(n["score"]) for n in p["top"]), reverse=True)
        assert {n["layer"] for n in p["top"]} <= {0, 1} and all(n["neuron_id"] == f"L{n['layer']}/N{n['neuron']}"
                                                                for n in p["top"])
        assert [t["layer"] for t in p["layer_totals"]] == [0, 1]
        assert set(p["edit_check"]) >= {"base", "top", "random", "top_edited", "random_edited", "predicted_top"}
    assert set(res["edit_check"]) >= {"top", "random"}
    assert raw.capture("t") is None                                      # no save_full: no npz at all
    assert not [f for f in os.listdir(raw.path("results", "t")) if f.endswith(".npz")]


def _independent_gxa(model, tok, layer, target, foil):
    """Activation x gradient at one layer with plain torch autograd: a forward pre-hook makes the down_proj input of
    that layer a fresh leaf (cutting only paths into it, which do not change d objective / d a there)."""
    store = {}

    def pre(mod, args):
        a = args[0].detach().requires_grad_(True)
        store["a"] = a
        return (a,)
    h = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(pre)
    try:
        ids = tok(PROMPT, return_tensors="pt").input_ids
        ti = tok(target, add_special_tokens=False).input_ids[0]
        fi = tok(foil, add_special_tokens=False).input_ids[0]
        with torch.enable_grad():
            lp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
            obj = lp[ti] - lp[fi]
            (g,) = torch.autograd.grad(obj, [store["a"]])
    finally:
        h.remove()
    a = store["a"].detach()
    return float(obj.detach()), (a.float() * g.float())[0]                     # [T, I]


def test_gxa_scores_equal_plain_autograd(local, tmp_path):
    res, raw = run(local, tmp_path, dict(unit_id="t", op="trace", args=dict(
        prompts=[PROMPT], targets=[" mat"], foils=[" dog"], top_k=5, save_full=True)))
    arrays = raw.capture("t")
    assert set(arrays) == {"p0_last", "p0_sum"} and arrays["p0_last"].shape == (2, 32)
    ctx = local.ctx(RawStore(str(tmp_path / "raw")))
    for layer in (0, 1):
        obj, s = _independent_gxa(ctx.model, ctx.tok, layer, " mat", " dog")
        assert res["prompts"][0]["objective"] == pytest.approx(obj, rel=1e-4, abs=1e-6)
        want_last, want_sum = s[-1].numpy(), s[1:].sum(0).numpy()
        scale = max(float(abs(want_last).max()), 1e-8)
        assert abs(arrays["p0_last"][layer] - want_last).max() <= 1e-3 * scale + 1e-7
        assert abs(arrays["p0_sum"][layer] - want_sum).max() <= 1e-3 * max(float(abs(want_sum).max()), 1e-8) + 1e-7
        assert float(abs(want_last).max()) > 0                          # not a check of zeros against zeros


def test_relp_runs_and_differs_from_gxa(local, tmp_path):
    args = dict(prompts=[PROMPT], targets=[" mat"], foils=[" dog"], top_k=5, save_full=True)
    g, raw_g = run(local, tmp_path / "g", dict(unit_id="g", op="trace", args=args))
    r, raw_r = run(local, tmp_path / "r", dict(unit_id="r", op="trace", args=dict(args, rule="relp")))
    assert r["rule"] == "relp" and _finite(r)
    assert r["prompts"][0]["objective"] == pytest.approx(g["prompts"][0]["objective"], rel=1e-4, abs=1e-6)  # forward-exact
    assert abs(raw_r.capture("r")["p0_last"] - raw_g.capture("g")["p0_last"]).max() > 0


def test_edit_check_zeroes_the_top_and_random_neurons(local, tmp_path):
    res, _ = run(local, tmp_path, dict(unit_id="t", op="trace", seed=11, args=dict(
        prompts=[PROMPT], targets=[" mat"], foils=[" dog"], top_k=10)))
    p = res["prompts"][0]
    ec = p["edit_check"]
    top = [(n["layer"], n["neuron"]) for n in p["top"]]
    rand = [NH.site(x) for x in ec["random_neurons"]]
    assert ec["n_top"] == 10 and ec["n_random"] == len(rand) == 10
    assert not set(top) & {(s.layer, s.index) for s in rand}                       # disjoint
    assert sorted(L for L, _ in top) == sorted(s.layer for s in rand)              # same layers, same counts
    assert ec["top"] != 0 and ec["random"] != 0
    assert ec["top"] == pytest.approx(ec["top_edited"] - ec["base"])
    assert ec["base"] == pytest.approx(p["objective"], rel=1e-4, abs=1e-6)
    # the same edits made by hand give the same objectives
    ctx = _ctx(local, tmp_path)
    ids = ctx.tok(PROMPT, return_tensors="pt").input_ids
    ti, fi = H._token(ctx, " mat"), H._token(ctx, " dog")
    by_hand = H._measure(ctx, ids, ti, fi, lambda: ctx.hooks.ablate([NH.Site(L, i) for L, i in top]))
    assert by_hand == pytest.approx(ec["top_edited"], rel=1e-5, abs=1e-6)
    by_hand_r = H._measure(ctx, ids, ti, fi, lambda: ctx.hooks.ablate(rand))
    assert by_hand_r == pytest.approx(ec["random_edited"], rel=1e-5, abs=1e-6)
    # the random draw is seeded: the same seed gives the same set, another seed another set
    again, _ = run(local, tmp_path / "again", dict(unit_id="t", op="trace", seed=11, args=dict(
        prompts=[PROMPT], targets=[" mat"], foils=[" dog"], top_k=10)))
    other, _ = run(local, tmp_path / "other", dict(unit_id="t", op="trace", seed=12, args=dict(
        prompts=[PROMPT], targets=[" mat"], foils=[" dog"], top_k=10)))
    assert again["prompts"][0]["edit_check"]["random_neurons"] == ec["random_neurons"]
    assert other["prompts"][0]["edit_check"]["random_neurons"] != ec["random_neurons"]


def _ctx(local, tmp_path):
    return local.ctx(RawStore(str(tmp_path / "raw")))


def test_trace_refuses_bad_args(local, tmp_path):
    raw = RawStore(str(tmp_path / "raw"))
    bad = [dict(prompts=[PROMPT], targets=[" mat"], rule="edge"),
           dict(prompts=[PROMPT], targets=[" mat"], top_k=0),
           dict(prompts=[PROMPT], targets=[" mat"], layers=[5]),
           dict(prompts=[PROMPT, PROMPT], targets=[" mat"])]
    for i, a in enumerate(bad):
        local.submit([dict(unit_id=f"b{i}", op="trace", args=a)], raw)
        assert raw.result(f"b{i}")["status"] == "error"


def test_trace_is_registered_on_both_sides():
    assert "trace" in H.BUILTIN and "trace" in O.BUILTIN and "trace" in O.host_ops()
    spec = O.OPS["trace"]
    assert spec.requires == ("prompts", "targets") and "rule=gxa|relp" in spec.accepts and spec.samples
    assert spec.unit_outputs({}) == ("json",) and spec.unit_outputs({"save_full": True}) == ("json", "npz")
    assert O.OPS["record"].unit_outputs({}) == ("json", "npz")            # other ops keep their fixed outputs


def test_the_pool_waits_for_an_npz_only_with_save_full():
    from interplab.exp.compute import ExpAdapter
    ad = ExpAdapter.__new__(ExpAdapter)
    plain = ad.unit_results(dict(unit_id="u1", op="trace", args=dict(prompts=["x"], targets=["y"])))
    full = ad.unit_results(dict(unit_id="u1", op="trace", args=dict(prompts=["x"], targets=["y"], save_full=True)))
    assert [os.path.splitext(f)[1] for f in plain] == [".json"]
    assert [os.path.splitext(f)[1] for f in full] == [".json", ".npz"]


def test_trace_demo_validates(tmp_path):
    exp = load_experiment(os.path.join(DEMO, "study.json"), raw=str(tmp_path / "raw"), log=lambda *a: None)
    assert [str(p) for p in exp.validate() if getattr(p, "level", "error") == "error"] == []
    units = exp.units()
    assert len(units) == 8 and {u["op"] for u in units} == {"trace"}
    assert all(isinstance(u["args"]["prompts"][0], list) and u["args"]["enable_thinking"] is False for u in units)


def test_trace_demo_runs_and_analyzes_on_the_tiny_model(tmp_path, monkeypatch):
    from interplab.exp.compute import LocalCompute as LC
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    folder = tmp_path / "studies" / "trace_demo"
    copy_study(DEMO, folder)
    exp = load_experiment(str(folder / "study.json"), raw=str(tmp_path / "raw"), log=lambda *a: None)
    assert exp.smoke()["passed"]
    out = exp.run(LC())
    assert out["cancelled"] is None and out["done"] == 8
    a = exp.do_analyze()
    m = a["measures"]
    assert m["n_prompts"] == 8 and 0 <= m["top_beats_random"] <= 1 and m["objective_gap"] is not None
    assert a["primary"] == dict(name="top_beats_random", value=m["top_beats_random"])
    assert a["common_refuse_neurons"] and all(1 <= n["in_top_of"] <= 4 for n in a["common_refuse_neurons"])


# slow
def test_trace_demo_smoke_passes_including_pool_local(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    folder = tmp_path / "studies" / "trace_demo"
    copy_study(DEMO, folder)
    exp = load_experiment(str(folder / "study.json"), raw=str(tmp_path / "raw"), log=lambda *a: None)
    r = exp.smoke(pool_local=True)
    assert r["passed"], r
    assert r["pool_local"]["ok"] and r["pool_local"]["kinds"] == ["trace"] and r["pool_local"]["error"] is None
    # save_full through the real host code: the npz is written, fetched and read back
    unit = dict(exp.units()[0])
    unit["args"] = dict(unit["args"], save_full=True)
    exp2 = load_experiment(str(folder / "study.json"), raw=str(tmp_path / "raw2"), log=lambda *a: None)
    pl = exp2.smoke_pool_local([unit])
    assert pl["ok"], pl
    from interplab.exp.records import StudyData
    data = StudyData(exp2.record, RawStore(exp2.raw.path("smoke_pool_local")), exp2.spec)
    (u,) = data.units()
    arrays = data.captures(u["unit_id"])
    assert set(arrays) == {"p0_last", "p0_sum"} and arrays["p0_last"].shape == (2, 32)
