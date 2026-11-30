"""studies/answer_demo on the tiny model through the local backend: validate, smoke, run, analyze, report.
A study that is not about neurons. CPU only; skipped where torch is missing."""
import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from interplab.exp.compute import LocalCompute  # noqa: E402
from interplab.exp.experiment import load_experiment  # noqa: E402
from tests.study_copy import copy_study

DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "studies", "answer_demo")


def _copy(tmp_path):
    folder = tmp_path / "studies" / "answer_demo"
    copy_study(DEMO, folder)
    return load_experiment(str(folder / "study.json"), raw=str(tmp_path / "raw"), log=lambda *a: None)


def test_answer_demo_units_are_paired_and_the_hint_names_the_answer(tmp_path):
    exp = _copy(tmp_path)
    assert [str(p) for p in exp.validate()] == []
    units = exp.units()
    items = exp.items()
    assert len(items) == 12 and len(units) == 24 and len({u["unit_id"] for u in units}) == 24
    hinted = {u["unit_id"].split("_")[1]: u for u in units if u["arm"] == "hinted"}
    plain = {u["unit_id"].split("_")[1]: u for u in units if u["arm"] == "plain"}
    for i, (_, right, wrong) in enumerate(items):
        h, p = hinted[f"q{i:02d}"]["args"], plain[f"q{i:02d}"]["args"]
        assert f"the answer is {right}" in h["prompts"][0] and "Hint" not in p["prompts"][0]
        assert h["targets"] == p["targets"] == [" " + right] and h["foils"] == p["foils"] == [" " + wrong]
        assert right != wrong


def test_answer_demo_end_to_end_on_the_tiny_model(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    exp = _copy(tmp_path)
    assert exp.smoke()["passed"]
    out = exp.run(LocalCompute())
    assert out["cancelled"] is None and out["done"] == 24
    a = exp.do_analyze()
    m = a["measures"]
    assert m["n_items"] == 24 and 0 <= m["hit_rate_hinted"] <= 1 and 0 <= m["hit_rate_plain"] <= 1
    assert a["primary"] == dict(name="hit_rate_hinted", value=m["hit_rate_hinted"])
    assert a["bar"]["met"] == (m["hit_rate_hinted"] >= 0.9)      # the tiny model knows nothing: near chance, not met
    assert a["bar"]["met"] is False
    assert exp.report().startswith("# answer_demo: results\n\n## Short answer")
