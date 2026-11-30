"""Test runs and real runs of one study are kept apart (interplab/exp/experiment.py: ``mode_problems``, ``clear_test``).

A run only sends units that have no result yet. So without this guard a paid run that follows a free test run of the
same study would count the tiny model's results as done, spend nothing and analyze test data."""
import json
import os
import shutil

import pytest

from interplab.exp import chain as C
from interplab.exp import experiment as E
from interplab.exp.compute import LocalCompute
from interplab.exp.experiment import load_experiment
from interplab.exp.spec import SpecError
from tests.study_copy import copy_study

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUIET = dict(log=lambda *a: None)


@pytest.fixture
def study(tmp_path, monkeypatch):
    """A copy of the demo study with its own raw store, already smoked; the test switch is on."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    folder = tmp_path / "studies" / "exp_demo"
    copy_study(os.path.join(KIT, "studies", "exp_demo"), folder)
    spec, raw = str(folder / "study.json"), str(tmp_path / "raw" / "exp_demo")
    assert load_experiment(spec, raw=raw, **QUIET).smoke()["passed"]
    return spec, raw


def rules(problems):
    return [p.rule for p in problems]


def test_run_mode_follows_the_test_switch(monkeypatch):
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    assert E.run_mode() == "test"
    monkeypatch.setenv("INTERPLAB_TEST", "0")
    assert E.run_mode() == "real"
    monkeypatch.delenv("INTERPLAB_TEST")
    assert E.run_mode() == "real"


def test_a_smoke_alone_leaves_no_mode_and_blocks_nothing(study, monkeypatch):
    spec, raw = study
    exp = load_experiment(spec, raw=raw, **QUIET)
    assert exp.stored_modes() == dict(lock=None, store=None)
    assert exp.mode_problems("real") == [] and exp.mode_problems("test") == []
    assert exp.clear_test() is None                      # nothing to clear: a smoke is not a run


def test_a_test_run_marks_the_lock_and_the_store_and_can_be_resumed(study):
    spec, raw = study
    exp = load_experiment(spec, raw=raw, **QUIET)
    out = exp.run(LocalCompute())
    assert out["done"] == 24
    assert exp.stored_modes() == dict(lock="test", store="test")
    assert json.load(open(os.path.join(raw, E.RUN_MODE_FILE)))["mode"] == "test"
    again = load_experiment(spec, raw=raw, **QUIET)
    assert "run_mode" not in rules(again.problems("run", test_model_ok=True))      # the same kind of run goes on
    assert again.run(LocalCompute())["done"] == 24


def test_a_real_run_is_refused_on_top_of_a_test_run(study, monkeypatch):
    spec, raw = study
    load_experiment(spec, raw=raw, **QUIET).run(LocalCompute())
    monkeypatch.delenv("INTERPLAB_TEST")
    exp = load_experiment(spec, raw=raw, **QUIET)
    found = [p for p in exp.problems("run", test_model_ok=True) if p.rule == "run_mode"]
    assert len(found) == 1 and "clear-test" in found[0].message and "test run" in found[0].message
    assert found[0].level == "error"
    with pytest.raises(SpecError) as e:
        exp.run(LocalCompute())
    assert "run_mode" in rules(e.value.problems)
    assert "run_mode" not in rules(exp.problems("validate"))              # validate is about the design, not the store


def test_a_test_run_is_refused_on_top_of_a_real_run(study, monkeypatch):
    spec, raw = study
    monkeypatch.delenv("INTERPLAB_TEST")
    exp = load_experiment(spec, raw=raw, **QUIET)
    exp.run(LocalCompute())                              # no switch: this counts as a real run
    assert exp.stored_modes() == dict(lock="real", store="real")
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    again = load_experiment(spec, raw=raw, **QUIET)
    found = [p for p in again.problems("run", test_model_ok=True) if p.rule == "run_mode"]
    assert len(found) == 1 and "real run" in found[0].message and "smoke" in found[0].message
    with pytest.raises(SpecError, match="nothing was moved"):
        again.clear_test()                               # a real run is never moved away
    assert os.path.exists(os.path.join(raw, "waves")) or os.listdir(raw)


def test_clear_test_moves_the_test_run_aside_and_keeps_the_smoke_receipt(study, monkeypatch):
    spec, raw = study
    exp = load_experiment(spec, raw=raw, **QUIET)
    exp.run(LocalCompute())
    exp.do_analyze()
    exp.report()
    folder = os.path.dirname(spec)
    assert all(os.path.exists(os.path.join(folder, n)) for n in ("lock.json", "results", "receipts", "RESULTS.md"))
    dest = exp.clear_test()
    assert dest.startswith(raw + ".test-") and os.path.isdir(os.path.join(dest, "store", "results"))
    assert sorted(os.listdir(os.path.join(dest, "record"))) == ["RESULTS.md", "lock.json", "receipts", "results"]
    assert not os.path.exists(raw)
    assert sorted(n for n in os.listdir(folder) if not n.startswith("__")) == ["smoke_receipt.json", "study.json", "study.py"]
    monkeypatch.delenv("INTERPLAB_TEST")
    fresh = load_experiment(spec, raw=raw, **QUIET)
    assert fresh.stored_modes() == dict(lock=None, store=None) and fresh.mode_problems() == []
    assert fresh.clear_test() is None


def test_clear_test_waits_for_a_warm_host_to_be_closed(study):
    spec, raw = study
    exp = load_experiment(spec, raw=raw, **QUIET)
    exp.run(LocalCompute())
    with open(os.path.join(raw, "WARM.json"), "w") as fh:
        json.dump(dict(dir="/hosts/one", kept=True, released=None), fh)
    with pytest.raises(SpecError, match="warm release"):
        exp.clear_test()
    assert os.path.exists(os.path.join(os.path.dirname(spec), "lock.json"))       # nothing moved
    with open(os.path.join(raw, "WARM.json"), "w") as fh:
        json.dump(dict(dir="/hosts/one", kept=True, released=1700000000.0), fh)
    assert exp.clear_test()


def test_a_record_that_does_not_say_its_kind_is_not_moved(study):
    spec, raw = study
    exp = load_experiment(spec, raw=raw, **QUIET)
    exp.run(LocalCompute())
    os.remove(os.path.join(raw, E.RUN_MODE_FILE))
    lock_path = exp.record.path("lock.json")
    lock = json.load(open(lock_path))
    lock.pop("run_mode")
    json.dump(lock, open(lock_path, "w"))
    assert exp.stored_modes() == dict(lock=None, store=None) and exp.mode_problems("real") == []
    with pytest.raises(SpecError, match="do not say which kind"):
        exp.clear_test()


def test_the_analysis_and_the_report_say_when_the_numbers_are_a_test_run(study, monkeypatch):
    spec, raw = study
    exp = load_experiment(spec, raw=raw, **QUIET)
    exp.run(LocalCompute())
    assert exp.do_analyze()["run_mode"] == "test"
    text = exp.report()
    short = text.split("## Setup")[0]
    assert "**This is a test run**" in short and "They are not results" in short
    # a real run's report carries no such line
    monkeypatch.delenv("INTERPLAB_TEST")
    other = os.path.join(os.path.dirname(raw), "real_store")
    for name in ("results", "receipts"):                 # a fresh record: no lock and no data of the test run
        shutil.rmtree(os.path.join(os.path.dirname(spec), name), ignore_errors=True)
    os.remove(os.path.join(os.path.dirname(spec), "lock.json"))
    real = load_experiment(spec, raw=other, **QUIET)
    real.run(LocalCompute())
    assert real.do_analyze()["run_mode"] == "real" and "test run" not in real.report()


def test_a_chain_refuses_up_front_when_a_link_holds_a_test_run(study, monkeypatch):
    spec, raw = study
    load_experiment(spec, raw=raw, **QUIET).run(LocalCompute())
    monkeypatch.delenv("INTERPLAB_TEST")
    monkeypatch.setenv("INTERPLAB_EXP_RAW", os.path.dirname(raw))
    msgs = C.link_problems(spec, "lambda", first=True, no_ledger=True)
    assert any("run_mode" in m and "clear-test" in m for m in msgs)


def test_the_clear_test_command(study, capsys):
    from interplab.exp import cli
    spec, raw = study
    os.environ["INTERPLAB_EXP_RAW"] = os.path.dirname(raw)
    assert cli.main(["clear-test", spec]) == 0
    assert "nothing to clear" in capsys.readouterr().out
    assert cli.main(["run", spec, "--backend", "local"]) == 0
    capsys.readouterr()
    assert cli.main(["clear-test", spec]) == 0
    out = capsys.readouterr().out
    assert "the test run was moved to" in out and ".test-" in out and "smoke receipt stays" in out
    assert not os.path.exists(os.path.join(os.path.dirname(spec), "lock.json"))


def test_the_report_of_a_study_that_started_a_gpu_carries_the_machines_other_time(study):
    """A study's own receipt counts its seconds on the GPU. Boot, idle and close time is in no study's receipt, so the
    report of the study that started the machine says what to settle."""
    spec, raw = study
    exp = load_experiment(spec, raw=raw, **QUIET)
    exp.run(LocalCompute())
    exp.do_analyze()
    assert "This study started the GPU" not in exp.report()
    os.makedirs(os.path.join(raw, "warm_host"))
    with open(os.path.join(raw, "warm_host", "shared_receipt.json"), "w") as fh:
        json.dump(dict(closed=True, total_usd=0.2185, shared_idle=dict(seconds=810.45, usd=0.1554),
                       studies={"exp_demo": dict(seconds=46.0, usd=0.0088)}), fh)
    exp.record.add_receipt(dict(at="2026-01-01T00:00:00Z", usd=0.0088, backend="pool", done=24, cancelled=None))
    text = exp.report()
    assert "Spent: 0.0088 USD" in text
    assert "boot, idle and close time: 0.1554 USD (the machine is closed)" in text
    assert "To settle in the ledger: 0.1642 USD" in text and "whole machine cost 0.2185 USD" in text
