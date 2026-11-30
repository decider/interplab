"""interplab/exp on the tiny model through the local backend: every GPU op, and the example study end to end (smoke,
run in two waves, analyze, report, the offline loader). CPU only; skipped where torch is missing."""
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from interplab.exp.compute import LocalCompute  # noqa: E402
from interplab.exp.experiment import load_experiment  # noqa: E402
from interplab.exp.records import RawStore, Study  # noqa: E402
from tests.study_copy import copy_study

DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "studies", "exp_demo")


@pytest.fixture(scope="module")
def local():
    return LocalCompute()


def run(local, tmp_path, unit):
    raw = RawStore(str(tmp_path / "raw"))
    local.submit([unit], raw)
    res = raw.result(unit["unit_id"])
    assert res["status"] == "ok", res
    return res, raw


def test_record_and_score_text(local, tmp_path):
    res, raw = run(local, tmp_path, dict(unit_id="r", op="record", args=dict(texts=["a b c", "one two"], layers=[0, 1])))
    cap = raw.capture("r")
    assert cap["L0"].shape[0] == 2 and cap["L1"].shape == cap["L0"].shape
    res2, _ = run(local, tmp_path, dict(unit_id="s", op="score_text", args=dict(texts=["a b c", "one two"],
                                                                                neurons=["L1/N3", "L0/N5"])))
    assert res2["scores"][0][0] == pytest.approx(float(cap["L1"][0, 3]), rel=1e-5)
    assert res2["scores"][1][1] == pytest.approx(float(cap["L0"][1, 5]), rel=1e-5)


def test_ablate_and_steer_change_margins(local, tmp_path):
    args = dict(prompts=["The cat sat on the"], targets=[" mat"], foils=[" dog"], neurons=["L1/N%d" % i for i in range(32)])
    a, _ = run(local, tmp_path, dict(unit_id="a", op="ablate", args=args))
    s, _ = run(local, tmp_path, dict(unit_id="s", op="steer", args=dict(args, mode="add", value=5.0)))
    assert a["base"] == s["base"]
    assert a["delta"][0] != 0 and s["delta"][0] != 0


def test_generate_and_agent_episode_record_caps(local, tmp_path):
    g, _ = run(local, tmp_path, dict(unit_id="g", op="generate", seed=1,
                                     args=dict(prompts=["hello"], max_new_tokens=4, n=2)))
    assert g["n"] == 2 and all(s["tokens"] <= 4 for s in g["samples"])
    assert g["cut_at_cap"] == sum(s["cut"] for s in g["samples"])
    e, _ = run(local, tmp_path, dict(unit_id="e", op="agent_episode", seed=1, args=dict(
        env="file_workspace", task=dict(prompt="list the files"), limits=dict(max_turns=2, max_new_tokens=6))))
    assert e["episode"]["end"] in ("cut_at_cap", "no_tool_call", "max_turns", "finished")
    assert e["episode"]["messages"][-1]["role"] in ("assistant", "tool")


def test_demo_study_end_to_end(tmp_path):
    folder = tmp_path / "studies" / "exp_demo"
    copy_study(DEMO, folder)
    sp = str(folder / "study.json")
    raw = str(tmp_path / "raw")
    exp = load_experiment(sp, raw=raw, log=lambda *a: None)
    assert exp.smoke()["passed"]
    out = exp.run(LocalCompute())
    assert out["cancelled"] is None and out["done"] == 24
    a = exp.do_analyze()
    m = a["measures"]
    assert m["n_neurons"] == 32 and 0 <= m["heldout_auc"] <= 1 and 0 <= m["fit_auc_gap"] <= 0.5 and 0 <= m["shuffle_p"] <= 1
    assert a["primary"] == dict(name="heldout_auc", value=m["heldout_auc"])
    assert a["bar"]["met"] == (m["heldout_auc"] >= 0.9)             # the bar reads the held-out number, never the fit one
    assert a["top_neuron"]["heldout_auc"] == m["heldout_auc"] and a["null"]["n"] == 200
    assert exp.report().startswith("# exp_demo: results\n\n## Short answer")
    data = Study.load(str(folder), raw=raw)
    numbers = data.units(arm="numbers")
    assert len(numbers) == 12 and data.captures("w0_numbers_0")["L1"].shape == (1, 32)
    # wave 0 holds the fit texts (even positions), wave 1 the held-out texts (odd positions): no text is in both
    assert sorted(u["unit_id"] for u in numbers) == sorted([f"w0_numbers_{i}" for i in range(0, 12, 2)] +
                                                           [f"w1_numbers_{i}" for i in range(1, 12, 2)])
    assert set(data.scores("width").values()) == {32.0}


def test_demo_study_pick_is_scored_on_texts_it_never_saw():
    """The demo's lesson: a neuron picked on a few texts looks perfect there by chance, and the held-out score says so."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("exp_demo_study", os.path.join(DEMO, "study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pick = mod.Study.pick_and_score
    rng = np.random.default_rng(0)
    # pure noise, many neurons: the pick is near perfect on the fit texts and at chance on the held-out texts
    held = []
    for _ in range(40):
        a, b, c, d = (rng.normal(size=(6, 2000)) for _ in range(4))
        j, fit, h = pick(a, b, c, d)
        assert fit >= 0.9
        held.append(h)
    assert 0.4 < float(np.mean(held)) < 0.6 and sum(h >= 0.9 for h in held) <= 2
    # a real signal in one neuron, in the "lower for arm a" direction: found, and scored in the direction it was picked
    a, b, c, d = (rng.normal(size=(6, 50)) for _ in range(4))
    a[:, 7] -= 8.0
    c[:, 7] -= 8.0
    assert pick(a, b, c, d) == (7, 1.0, 1.0)
