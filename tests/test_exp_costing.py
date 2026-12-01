"""The receipts cost model (interplab/exp/costing.py): receipts cite real files, the time rule matches the studies that
applied it by hand, and `python -m interplab.exp cost` adds the model only for a study that asks for it."""
import json
import os

import pytest

from interplab.exp import cli
from interplab.exp import costing as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDIES = os.path.join(ROOT, "studies")


def _json(rel):
    with open(os.path.join(ROOT, rel)) as fh:
        return json.load(fh)


def test_every_receipt_has_a_source_and_sane_numbers():
    R = C.Receipts.load()
    rows = list(R.rows())
    assert {t for t, _, _ in rows} >= {"minutes", "hourly_usd"}
    assert {"boot", "setup", "close", "fetch_close"} <= set(R.minutes)
    for table, name, row in rows:
        assert row.get("source"), (table, name)
        if table == "hourly_usd":
            assert row["usd"] > 0, name
        elif table == "minutes":
            assert 0 < row["expected"] <= row["slow"], name
        else:
            assert 0 < row["slow"] <= row["expected"], name   # a slow rate is lower


def test_receipts_file_has_the_measured_phases_and_eight_single_gpu_prices():
    R = C.Receipts.load()
    assert R.phase("boot")[:2] == (9.4, 25.0)             # the slow boot is the rule's 25-minute allowance
    assert R.phase("boot")[1] == C.RULE_BOOT_MINUTES
    assert R.phase("setup")[:2] == (2.4, 4.0)
    assert R.phase("close")[:2] == (4.8, 6.3)
    assert R.phase("fetch_close")[:2] == (6.8, 10.3)
    assert R.phase("boot_small_model")[:2] == (6.8, 25.0)  # the kit's own first paid run; the slow value stays the allowance
    assert R.rate("hf_generate_4b_one_at_a_time")[:2] == (19.7, 16.8)
    assert set(R.rates) == {"hf_generate_4b_one_at_a_time"}
    assert len(R.prices) == 8 and all(t.startswith("gpu_1x_") for t in R.prices)
    assert R.hourly("gpu_1x_a10")[0] == 1.29
    with pytest.raises(KeyError, match="no rate receipt 'gen_anything'"):
        R.rate("gen_anything")
    with pytest.raises(KeyError, match="no price receipt 'gpu_8x_unknown'"):
        R.hourly("gpu_8x_unknown")


@pytest.mark.parametrize("sid", ["exp_demo", "surprisal_demo", "trace_demo"])
def test_example_studies_have_a_time_limit_at_or_above_the_rule(sid):
    h = _json(os.path.join("studies", sid, "study.json"))["hardware"]
    assert h["max_minutes"] >= C.max_minutes_by_rule(h["work_minutes_estimate"])


def test_rule_rounds_up_and_worst_case():
    assert C.max_minutes_by_rule(10) == 45 and C.max_minutes_by_rule(10.01) == 46
    assert C.worst_usd(177, 3.29) == 9.7055                # 177 minutes at 3.29 USD/h
    assert C.worst_usd(60, 2.0, gpus=3) == 6.0


def test_cost_model_from_phases():
    n_tokens = 100.0 * 60 * 20                             # 20 minutes at 100 tok/s, 40 minutes at the slow 50 tok/s
    phases = [C.fixed("boot"), C.fixed("setup"),
              C.tokens("generate", n_tokens, (100.0, 50.0), source="test rate"),
              C.minutes("analysis", 2.0, slow=3.0, source="test slice"),
              C.fixed("fetch_close", times=2), C.fixed("close")]
    m = C.cost_model(phases, ["gpu_1x_h100_pcie", "gpu_1x_h100_sxm5"])
    work = 2.4 + 20.0 + 2.0 + 2 * 6.8 + 4.8
    assert m["expected"]["work_min"] == pytest.approx(work, abs=0.01)
    assert m["expected"]["boot_min"] == 9.4 and m["slow"]["boot_min"] == 25.0
    assert m["expected"]["session_min"] == pytest.approx(work + 9.4, abs=0.01)
    assert m["slow"]["work_min"] == pytest.approx(4.0 + 40.0 + 3.0 + 2 * 10.3 + 6.3, abs=0.01)
    assert m["gpu_type"] == "gpu_1x_h100_sxm5" and m["hourly_usd"] == 4.89     # the priciest allowed type
    assert m["max_minutes_by_rule"] == m["max_minutes"] == C.max_minutes_by_rule(work) == 111
    assert m["worst_usd"] == C.worst_usd(111, 4.89) and m["meets_rule"]
    text = C.note(m)
    assert f"boot allowance + 2 x work: 25 + 2 x {work:.1f} gives 111" in text and "Worst case: 111 min x 4.89 USD/h" in text
    assert "fetch_close x 2: 13.6 / 20.6 min" in text

    short = C.cost_model(phases, 3.79, max_minutes=60)
    assert not short["meets_rule"] and not short["slow_fits"] and "BELOW the rule" in C.note(short)


def test_phases_need_sources_and_known_receipts():
    with pytest.raises(ValueError):
        C.minutes("x", 1.0)
    with pytest.raises(ValueError):
        C.tokens("x", 100, (10.0, 5.0))
    m = C.estimate([C.tokens("x", 600, (10.0, 5.0), slow_tokens=900, source="given")])
    assert m["expected"]["work_min"] == 1.0 and m["slow"]["work_min"] == 3.0
    with pytest.raises(KeyError, match="no minutes receipt 'nope'"):
        C.estimate([C.fixed("nope")])


STUDY_WITH_PHASES = '''
from interplab.exp import costing as C
from interplab.exp.experiment import Experiment


class Study(Experiment):
    def cost_phases(self):
        return [C.fixed("boot"), C.fixed("setup"), C.minutes("record", 10.0, source="test"), C.fixed("close")]

    def analyze(self, data):
        return dict(measures={})
'''


def _study(tmp_path, py, sid):
    folder = tmp_path / sid
    folder.mkdir()
    doc = dict(id=sid, kind="gpu", question="Does the cost command add the receipts model?",
               arms=[dict(name="a")], measures=[dict(name="m", primary=True)],
               bar=dict(measure="m", rule=">=", threshold=1), stop_rule=dict(conditions=["done"]), cap_usd=5.0,
               hardware=dict(gpu_types={"gpu_1x_h100_pcie": 3.79}, max_gpus=1, max_minutes=60,
                             work_minutes_estimate=17.2), ops=[dict(name="r", op="record")])
    (folder / "study.json").write_text(json.dumps(doc))
    if py:
        (folder / "study.py").write_text(py)
    return str(folder / "study.json")


def test_cost_cli_is_additive(tmp_path, capsys):
    plain = _study(tmp_path, None, "plain")
    assert cli.main(["cost", plain]) == 0
    assert "cost_model" not in capsys.readouterr().out

    with_phases = _study(tmp_path, STUDY_WITH_PHASES, "phased")
    assert cli.main(["cost", with_phases]) == 0
    out = capsys.readouterr().out
    rows = json.loads(out[:out.index("\n}\n") + 3])
    m = rows["cost_model"]
    assert m["expected"]["work_min"] == pytest.approx(2.4 + 10.0 + 4.8)
    assert m["max_minutes"] == 60 and m["max_minutes_by_rule"] == 60 and m["worst_usd"] == rows["gpu_usd"]
    assert "Cost (interplab/exp/costing.py" in out


def test_a_study_that_attaches_to_a_warm_host_has_no_boot_allowance_in_the_rule():
    """No boot phase (a study that attaches): the rule is 2 x the work, not 25 + 2 x the work; with a boot phase it is unchanged."""
    warm = [C.minutes("gen", 40.0, 80.0, source="test"), C.fixed("setup", times=3)]
    m = C.cost_model(warm, 3.79, max_minutes=105)
    assert m["boot_allowance_min"] == 0.0 and m["max_minutes_by_rule"] == 95 and m["meets_rule"]
    assert "boot allowance + 2 x work: 0 + 2 x 47.2 gives 95" in C.note(m)
    booted = C.cost_model([C.fixed("boot")] + warm, 3.79, max_minutes=105)
    assert booted["boot_allowance_min"] == 25.0 and booted["max_minutes_by_rule"] == 120 and not booted["meets_rule"]
