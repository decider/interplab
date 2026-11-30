"""Experiment's API caller and the ledger gate of a paid run: ``default_caller`` (None without an API cap, a capped
Caller with one), a smoke run of a study with an LLM judge (the mock answers, no real call), and
``studygate.exp.cli.ledger_problem`` (when a run on a rented GPU may start, as far as the budget ledger goes)."""
import json
import os

import pytest

from studygate.common import llm as CL
from studygate.exp import cli
from studygate.exp.evaluators import make_evaluator
from studygate.exp.experiment import load_experiment
from studygate.exp.spec import load_spec
from studygate.ledger import api as LG

STUDY_PY = '''
from studygate.exp.experiment import Experiment


class Study(Experiment):
    def next_units(self, done):
        if done.raw.waves():
            return []
        return [dict(op="echo", arm=("a" if i % 2 == 0 else "b"), args=dict(i=i, texts=["answer %d" % i]))
                for i in range(4)]

    def analyze(self, data):
        return dict(measures=dict(n_ok=len([u for u in data.done() if u["status"] == "ok"]),
                                  grade=[s for s in data.scores("j").values()][0] if data.scores("j") else None))
'''


def doc(**over):
    d = dict(id="caller_demo", kind="api", question="Does the judge grade each answer?",
             arms=[dict(name="a"), dict(name="b", role="control")],
             measures=[dict(name="n_ok", primary=True), dict(name="grade", evaluator="j")],
             bar=dict(measure="n_ok", rule=">=", threshold=1), stop_rule=dict(conditions=["all units done"]),
             cap_usd=1.0, seeds=dict(units=1), health=[dict(metric="error_share", max=0.9)],
             ops=[dict(name="e", op="echo")],
             evaluators=[dict(name="j", kind="llm_judge", model=CL.HAIKU, cap_usd=0.5, args=dict(field="echo.texts.0"))])
    d.update(over)
    return d


def make(tmp_path, d, sid="caller_demo"):
    folder = tmp_path / "studies" / sid
    folder.mkdir(parents=True)
    (folder / "study.json").write_text(json.dumps(dict(d, id=sid)))
    (folder / "study.py").write_text(STUDY_PY)
    return str(folder / "study.json")


def exp_for(tmp_path, d, sid="caller_demo", **kw):
    return load_experiment(make(tmp_path, d, sid), raw=str(tmp_path / "raw" / sid), log=lambda *a: None, **kw)


def no_judge(d):
    return dict(d, evaluators=[], measures=[dict(name="n_ok", primary=True)], cap_usd=0)


# ------------------------------------------------------------------------------------------------ default_caller
def test_default_caller_is_none_when_the_spec_has_no_api_cap(tmp_path):
    exp = exp_for(tmp_path, no_judge(doc()))
    assert exp.spec.api_caps_usd() == 0
    assert exp.default_caller() is None
    assert exp.api_caller() is None            # outside test mode nothing may call a paid API


def test_default_caller_is_capped_by_the_evaluator_and_keeps_a_log_and_cache_in_the_raw_store(tmp_path):
    exp = exp_for(tmp_path, doc())
    c = exp.default_caller()
    assert isinstance(c, CL.Caller) and c.cap == pytest.approx(0.5)
    assert c.log_path == exp.raw.path("api_calls.jsonl")
    assert os.path.dirname(c.log_path) == os.path.dirname(exp.raw.path("x"))
    assert exp.api_caller() is exp.api_caller()          # one caller per study, made once
    assert exp.api_caller().cap == pytest.approx(0.5)


def test_the_cap_adds_every_evaluator_and_every_api_op(tmp_path):
    d = doc(evaluators=[dict(name="j", kind="llm_judge", model=CL.HAIKU, cap_usd=0.5, args=dict(field="echo.texts.0")),
                        dict(name="k", kind="llm_judge", model=CL.HAIKU, cap_usd=0.25, args=dict(field="echo.texts.0"))],
            ops=[dict(name="e", op="echo", args=dict(api_cap_usd=0.125))])
    exp = exp_for(tmp_path, d, "caps")
    assert exp.spec.api_caps_usd() == pytest.approx(0.875)
    assert exp.default_caller().cap == pytest.approx(0.875)


def test_a_caller_given_to_the_study_is_used_as_it_is(tmp_path):
    mine = CL.Caller(str(tmp_path / "calls.jsonl"), 1.0, client=CL.MockClient(reply={"score": 3, "reason": "x"}))
    exp = exp_for(tmp_path, doc(), caller=mine)
    assert exp.api_caller() is mine


def test_test_mode_gives_the_smoke_mock_never_the_real_caller(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    monkeypatch.setattr(CL, "real_client", lambda *a, **k: pytest.fail("a real client was made"))
    exp = exp_for(tmp_path, doc())
    c = exp.api_caller()
    assert isinstance(c._client, CL.MockClient)


def test_a_study_with_an_api_cap_needs_the_judge_key_before_a_real_run(tmp_path, monkeypatch):
    exp = exp_for(tmp_path, doc())
    msgs = [str(p) for p in exp.api_key_problems()]
    assert len(msgs) == 1 and "STUDYGATE_ANTHROPIC_KEY" in msgs[0]
    monkeypatch.setenv("STUDYGATE_ANTHROPIC_KEY", "fake-key-for-the-test")
    assert exp.api_key_problems() == []
    assert exp_for(tmp_path, no_judge(doc()), "nocap").api_key_problems() == []


# ------------------------------------------------------------------------------------------------ smoke with a judge
def test_smoke_of_a_study_with_an_llm_judge_makes_no_real_call(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDYGATE_ANTHROPIC_KEY", raising=False)
    monkeypatch.setattr(CL, "real_client", lambda *a, **k: pytest.fail("a real client was made"))
    exp = exp_for(tmp_path, doc())
    exp.default_caller = lambda: pytest.fail("the smoke run asked for the paid caller")
    r = exp.smoke()
    assert r["passed"], r
    assert exp.caller is None                                   # the study's own caller is put back after the smoke run
    log = exp.raw.path("smoke", "api_calls.jsonl")
    assert os.path.exists(log)
    rows = [json.loads(line) for line in open(log)]
    assert len(rows) >= 1 and all(row["ok"] and row["tag"] == "judge:j" for row in rows)
    assert not os.path.exists(exp.raw.path("api_calls.jsonl"))   # the real call log was never started
    cache = exp.raw.path("smoke", "api_cache.jsonl")
    assert not os.path.exists(cache)


def test_smoke_judge_grades_come_from_the_mock_reply(tmp_path):
    exp = exp_for(tmp_path, doc())
    c = exp.smoke_caller(exp.raw)
    out = c.ask(CL.HAIKU, "rubric", "an answer", schema=dict(type="object"), tag="judge:j")
    assert out["data"]["score"] == 5 and "no model was called" in out["data"]["reason"]
    assert isinstance(c._client, CL.MockClient) and c._client.n == 1


# ------------------------------------------------------------------------------------------------ ledger_problem
@pytest.fixture
def ledger(tmp_path, monkeypatch):
    root = tmp_path / "ledger"
    monkeypatch.setenv("STUDYGATE_LEDGER", str(root))
    return root


def lambda_spec(tmp_path, **over):
    d = doc(kind="gpu", cap_usd=10.0, hardware=dict(gpu_types={"gpu_1x_a10": 1.2}, max_gpus=1, max_minutes=60,
                                                    work_minutes_estimate=5),
            models=dict(run={"repo": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c"}),
            ops=[dict(name="cap", op="record", args=dict(layers=[1]))],
            evaluators=[dict(name="j", kind="llm_judge", model=CL.HAIKU, cap_usd=0.5, args=dict(field="echo.texts.0"))],
            health=[dict(metric="error_share", max=0.5, after_units=2)])
    d.update(over)
    return load_spec(make(tmp_path, d, "ledger_demo"))


def test_a_run_that_is_not_on_lambda_needs_no_ledger(tmp_path, ledger):
    spec = lambda_spec(tmp_path)
    assert not ledger.exists()
    for backend in ("local", "pool-local"):
        assert cli.ledger_problem(spec, backend) is None


def test_a_lambda_run_with_no_ledger_gets_a_message_that_says_how_to_start_one(tmp_path, ledger):
    spec = lambda_spec(tmp_path)
    msg = cli.ledger_problem(spec, "lambda")
    assert msg and "ledger is not ready" in msg
    assert "python -m studygate.ledger init --ceiling" in msg and "--step ledger_demo" in msg


def test_a_reservation_below_the_worst_case_names_the_amounts(tmp_path, ledger):
    spec = lambda_spec(tmp_path)
    need = spec.worst_case_usd()
    assert need == pytest.approx(1.2 + 0.5)                                    # 60 min at 1.20 USD/h plus the judge cap
    LG.init("100", root=ledger)
    msg = cli.ledger_problem(spec, "lambda")
    assert msg and "holds 0.00 USD" in msg and f"{need:.2f}" in msg and "ledger_demo" in msg
    assert "--add" not in msg                                                   # nothing reserved yet: a plain reserve
    LG.reserve("ledger_demo", "1.00", root=ledger)
    msg = cli.ledger_problem(spec, "lambda")
    assert msg and "holds 1.00 USD" in msg and "1.70 USD" in msg and msg.endswith("--add")


def test_a_reservation_that_covers_the_worst_case_passes(tmp_path, ledger):
    spec = lambda_spec(tmp_path)
    LG.init("100", root=ledger)
    LG.reserve("ledger_demo", "1.70", root=ledger)
    assert cli.ledger_problem(spec, "lambda") is None
    LG.release("ledger_demo", root=ledger)
    LG.reserve("ledger_demo", "5", root=ledger)                                 # more than needed is fine
    assert cli.ledger_problem(spec, "lambda") is None


def test_a_reservation_for_another_step_does_not_count(tmp_path, ledger):
    spec = lambda_spec(tmp_path)
    LG.init("100", root=ledger)
    LG.reserve("some_other_study", "50", root=ledger)
    msg = cli.ledger_problem(spec, "lambda")
    assert msg and "holds 0.00 USD" in msg


def test_skip_turns_the_ledger_check_off(tmp_path, ledger):
    spec = lambda_spec(tmp_path)
    assert not ledger.exists()
    assert cli.ledger_problem(spec, "lambda", skip=True) is None


def interactive_stops_at(tmp_path, monkeypatch, capsys, *flags):
    """Run ``interactive`` up to the point where it would make its compute; return (how far it got, what it printed)."""
    from studygate.exp import compute

    def reached(*a, **k):
        raise RuntimeError("past the gates")
    monkeypatch.setattr(compute, "make_compute", reached)
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    path = str(tmp_path / "studies" / "ledger_demo" / "study.json")
    argv = ["interactive", path, "--max-usd", "1.5", "--max-minutes", "5", *flags]
    try:
        rc = cli.main(argv)
    except RuntimeError as e:
        return str(e), capsys.readouterr().out
    return rc, capsys.readouterr().out


def test_interactive_refuses_a_paid_backend_and_honours_real_model(tmp_path, ledger, monkeypatch, capsys):
    """``interactive`` never starts a paid run (it skips the rules, the smoke test and the lock), whatever the ledger
    holds; a run on this machine needs the test switch or ``--real-model``. The old paid flags still parse and do
    nothing (so old command lines get the refusal text, not an argparse error); ``--experimental`` is gone."""
    lambda_spec(tmp_path)                                                       # writes studies/ledger_demo/
    monkeypatch.delenv("STUDYGATE_TEST", raising=False)
    got, out = interactive_stops_at(tmp_path, monkeypatch, capsys, "--backend", "lambda")
    assert got == 1 and "never starts a paid run" in out
    LG.init("100", root=ledger)
    LG.reserve("ledger_demo", "5.00", root=ledger)                              # a big reservation changes nothing
    got, out = interactive_stops_at(tmp_path, monkeypatch, capsys, "--backend", "lambda")
    assert got == 1 and "never starts a paid run" in out
    for kept in (["--allow-launch"], ["--no-ledger"], ["--wait-capacity", "5"], ["--max-gpus", "2"]):
        got, out = interactive_stops_at(tmp_path, monkeypatch, capsys, "--backend", "lambda", *kept)
        assert got == 1 and "never starts a paid run" in out
    with pytest.raises(SystemExit):
        interactive_stops_at(tmp_path, monkeypatch, capsys, "--backend", "lambda", "--experimental")
    capsys.readouterr()
    got, out = interactive_stops_at(tmp_path, monkeypatch, capsys, "--backend", "local")
    assert got == 1 and "--real-model" in out
    got, out = interactive_stops_at(tmp_path, monkeypatch, capsys, "--backend", "local", "--real-model")
    assert got == "past the gates"


# ------------------------------------------------------------------------------------------------ judge score range
@pytest.mark.parametrize("reply,value,has_error", [
    ({"score": 7, "reason": "ok"}, 7.0, False), ({"score": 1, "reason": "lowest"}, 1.0, False),
    ({"score": 10, "reason": "highest"}, 10.0, False), ({"score": 11, "reason": "too high"}, None, True),
    ({"score": 0, "reason": "too low"}, None, True), ({"score": "7", "reason": "text"}, None, True),
    ({"score": True, "reason": "bool"}, None, True), ({"reason": "no score"}, None, False)])
def test_a_judge_score_outside_one_to_ten_is_no_score(tmp_path, reply, value, has_error):
    use = load_spec(make(tmp_path, doc(), "range")).evaluator("j")
    caller = CL.Caller(str(tmp_path / "calls.jsonl"), 1.0, client=CL.MockClient(reply=reply))
    s = make_evaluator(use, caller=caller)({"echo": {"texts": ["an answer"]}})
    assert s.value == value and ("error" in s.detail) is has_error


def test_an_evaluator_that_no_measure_names_is_warned_about(tmp_path):
    exp = exp_for(tmp_path, doc(measures=[dict(name="n_ok", primary=True)]), "unused")
    hits = [p for p in exp.validate() if p.rule == "evaluators_registered" and "'j'" in str(p)]
    assert len(hits) == 1 and hits[0].level == "warning" and "no measure names it" in str(hits[0])
    assert not [p for p in exp_for(tmp_path, doc(), "used").validate() if "no measure names it" in str(p)]


def test_the_report_says_how_many_units_a_grader_left_without_a_score(tmp_path):
    """A judge reply cut at its own token limit gives no score. The measure then rests on fewer units, and the
    results page must say so (the kit's second paid run had 47 of 48 answers scored and the page was silent)."""
    client = CL.MockClient(reply={"score": 4, "reason": "fine"})
    mine = CL.Caller(str(tmp_path / "calls.jsonl"), 1.0, client=client)
    from studygate.exp.compute import ApiCompute, LocalCompute
    exp = exp_for(tmp_path, doc(), caller=mine)
    exp.smoke()
    exp.run(LocalCompute(api=ApiCompute(mine)))
    exp.do_analyze()
    assert "without a score" not in exp.report()
    rows = exp.raw.scores("j")
    uid = sorted(rows)[0]
    exp.raw.add_scores("j", [dict(unit_id=uid, value=None, cost_usd=0.0001, detail=dict(reason=None, stop="max_tokens"))])
    text = exp.report()
    assert f"The grader j left 1 of {len(rows)} units without a score" in text and "scores/j.jsonl" in text
