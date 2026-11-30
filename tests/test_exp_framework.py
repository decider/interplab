"""The experiment framework (studygate/exp): validator, lifecycle, waves, resume, early cancel, locks, evaluators, the
offline loader, explore, follow-ups, the pool backend at 1 and 2 GPUs on emulated hosts. No torch, no GPU, no paid
calls (MockClient). The tiny-model tests are in test_exp_tiny.py."""
import copy
import json
import os

import numpy as np
import pytest

from studygate.common import llm
from studygate.common import stats
from studygate.exp import ops as O
from studygate.exp import rules as R
from studygate.exp.analysis import neurons as N
from studygate.exp.compute import LocalCompute, ApiCompute, PoolCompute, ExpAdapter
from studygate.exp.evaluators import Score, make_evaluator
from studygate.exp.experiment import load_experiment
from studygate.exp.explore import create_followup, explore
from studygate.exp.records import Study
from studygate.exp.spec import SpecError, load_spec, locked_doc, locked_hash, parse, spec_hash
from studygate.host import nm_exp_agent as AG
from studygate.host import nm_exp_ops

PIN = {"repo": "trl-internal-testing/tiny-Qwen3ForCausalLM", "revision": "25bb9b8963688237e94750f6f3e48f1947d3c7a3"}
BIG = {"repo": "Qwen/Qwen3-32B", "revision": "9216db5781bf21249d130ec9da846c4624c16137"}
REAL = {"repo": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c"}   # host_config.json's default model.run


def quiet(*a):
    pass


def cpu_doc(**over):
    d = dict(id="demo", kind="cpu", question="Does the plumbing carry every unit through?",
             arms=[dict(name="a"), dict(name="b", role="control")],
             measures=[dict(name="n_ok", primary=True)], bar=dict(measure="n_ok", rule=">=", threshold=1),
             stop_rule=dict(conditions=["all units done"]), cap_usd=0,
             ops=[dict(name="e", op="echo")])
    d.update(over)
    return d


def gpu_doc(**over):
    d = cpu_doc(kind="gpu", cap_usd=5.0, hardware=dict(gpu_types={"gpu_1x_a10": 0.86}, max_gpus=1, max_minutes=60,
                                                       work_minutes_estimate=5),
                seeds=dict(units=1), health=[dict(metric="error_share", max=0.5, after_units=2)],
                models=dict(run=REAL), ops=[dict(name="cap", op="record", args=dict(layers=[1]))])
    d.update(over)
    return d


STUDY_PY = '''
from studygate.exp.experiment import Experiment


class Study(Experiment):
    n_waves = 1
    per_wave = 3

    def next_units(self, done):
        k = len(done.raw.waves())
        if k >= self.n_waves:
            return []
        return [dict(op="echo", arm=("a" if i % 2 == 0 else "b"), args=dict(i=i, wave=k, texts=["t%d" % i]))
                for i in range(self.per_wave)]

    def analyze(self, data):
        return dict(measures=dict(n_ok=len([u for u in data.done() if u["status"] == "ok"])))
'''


def make_study(tmp_path, doc, study_py=STUDY_PY, sid=None):
    folder = tmp_path / "studies" / (sid or doc["id"])
    folder.mkdir(parents=True)
    (folder / "study.json").write_text(json.dumps(doc))
    if study_py:
        (folder / "study.py").write_text(study_py)
    return str(folder / "study.json")


def exp_for(tmp_path, path, **kw):
    kw.setdefault("raw", str(tmp_path / "raw" / os.path.basename(os.path.dirname(path))))
    kw.setdefault("log", quiet)
    return load_experiment(path, **kw)


def ids(problems):
    return {p.rule for p in problems}


# ------------------------------------------------------------------------------------------------ validator
def test_good_designs_pass(tmp_path):
    for doc in (cpu_doc(), gpu_doc()):
        assert R.errors(exp_for(tmp_path, make_study(tmp_path, doc, sid=doc["kind"])).validate()) == []


def test_validator_lists_every_problem_with_reasons(tmp_path):
    O.register_op(O.OpSpec("test_train", trains=True, gpu=True))
    try:
        doc = gpu_doc(
            measures=[dict(name="m1", primary=True), dict(name="m2", primary=True, evaluator="ghost")],
            bar=dict(measure="m9", rule=">="), stop_rule=dict(conditions=[]), cap_usd=0.5,
            hardware=dict(gpu_types={"gpu_1x_h100": 3.0}, max_gpus=7, max_minutes=20, work_minutes_estimate=10),
            ops=[dict(name="g", op="generate", reads=["later"]), dict(name="later", op="record"),
                 dict(name="t", op="test_train", reward=["mon"]), dict(name="x", op="nope")],
            evaluators=[dict(name="mon", kind="llm_judge", monitor=True, model="m", cap_usd=1)],
            claims=["detection"], rule_packs=["detection"], models=dict(run=dict(repo="x/y", revision="main")),
            question="Short", health=[], seeds={})
        doc["arms"][1]["params"] = {"note": "sk-ant-" + "a" * 30}
        sp = make_study(tmp_path, doc, study_py=None)
        p = R.validate(load_spec(sp))
    finally:
        O.OPS.pop("test_train")
    got = ids(p)
    for rule in ("one_primary", "bar_on_primary", "stop_rule", "question", "worst_case_under_cap", "max_gpus_limit",
                 "time_limit_generous", "gen_caps_present", "health_checks", "ops_registered",
                 "evaluators_registered", "twins_for_detection", "no_monitor_reward", "stage_reads",
                 "seeds_present", "pinned_models", "no_credentials"):
        assert rule in got, rule
    text = "\n".join(str(x) for x in p)
    assert "2 primary measures" in text and "prevents:" in text and "above cap_usd 0.50" in text
    assert "reads 'later', which is not an earlier op" in text


def test_detection_rule_pack_is_off_by_default_and_runs_when_asked(tmp_path):
    O.register_op(O.OpSpec("test_train", trains=True, gpu=True))
    try:
        def problems(**extra):
            doc = gpu_doc(claims=["detection"], ops=[dict(name="t", op="test_train")], **extra)
            sp = make_study(tmp_path, doc, sid="p%d" % len(list(tmp_path.glob("studies/*"))))
            return R.validate(load_spec(sp))
        off = ids(problems())
        assert "twins_for_detection" not in off and "no_monitor_reward" not in off
        on = ids(problems(rule_packs=["detection"]))
        assert {"twins_for_detection", "no_monitor_reward"} <= on
    finally:
        O.OPS.pop("test_train")
    assert [r[0] for r in R.PACKS["detection"]] == ["twins_for_detection", "no_monitor_reward"]
    assert not {"twins_for_detection", "no_monitor_reward"} & {r[0] for r in R.RULES}


def test_unknown_rule_pack_is_an_error_and_packs_change_the_lock(tmp_path):
    spec = load_spec(make_study(tmp_path, cpu_doc(rule_packs=["detecton"]), sid="typo"))
    assert "rule_packs_known" in ids(R.validate(spec))
    plain = load_spec(make_study(tmp_path, cpu_doc(), sid="plain"))
    packed = load_spec(make_study(tmp_path, cpu_doc(rule_packs=["detection"]), sid="packed"))
    assert "rule_packs" not in plain.to_doc() and "rule_packs" not in locked_doc(plain)
    assert locked_doc(packed)["rule_packs"] == ["detection"] and locked_hash(plain) != locked_hash(packed)


def test_schema_problems_all_at_once(tmp_path):
    doc = cpu_doc(cap_usd="free", measures=[dict(primary=True)], kind="tpu")
    doc["tpyo"] = 1
    with pytest.raises(SpecError) as e:
        load_spec(make_study(tmp_path, doc, study_py=None))
    msgs = "\n".join(str(p) for p in e.value.problems)
    assert "cap_usd: must be float" in msgs and "kind: must be one of" in msgs and "tpyo: unknown field" in msgs
    assert "measures[0].name: is required" in msgs


def test_generation_rules(tmp_path):
    doc = gpu_doc(kind="api", cap_usd=5, hardware={}, seeds=dict(generation=1, units=1),
                  ops=[dict(name="ep", op="api_agent_episode", args=dict(api_cap_usd=1))],
                  generation=dict(max_new_tokens=2048, pilot_longest_message_tokens=1500),
                  health=[dict(metric="cut_at_cap_share", max=0.3)])
    p = R.validate(load_spec(make_study(tmp_path, doc, study_py=None)))
    t = "\n".join(str(x) for x in p)
    assert "max_new_tokens 2048 < 2 x the pilot's longest message 1500" in t
    assert "cut_at_cap_share max must be at most 0.1" in t
    assert "kv_budget" not in ids(p)   # api episodes have no KV budget of ours


def test_run_refused_without_smoke_receipt(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc()))
    with pytest.raises(SpecError) as e:
        exp.run(LocalCompute())
    assert "smoke_passed" in ids(e.value.problems)


def test_ops_support_args_rule(tmp_path):
    """A study once was costed on a generation mode that did not exist: the spec, a wave plan and the units
    themselves are checked against each op's OpSpec.accepts."""
    gen = dict(generation=dict(max_new_tokens=64), seeds=dict(generation=1, units=1),
               health=[dict(metric="cut_at_cap_share", max=0.1)])
    doc = gpu_doc(ops=[dict(name="g", op="generate", args=dict(edit=dict(neurons=["L1:2"]), backend="vllm",
                                                                    max_new_tokens=64)),
                       dict(name="cap", op="record", args=dict(reduce="median"))],
                  waves=dict(rule="one wave", plan=[dict(op="g", args=dict(poles=[1]))]), **gen)
    p = R.validate(load_spec(make_study(tmp_path, doc, study_py=None)))
    bad = [x for x in p if x.rule == "ops_support_args"]
    text = "\n".join(str(x) for x in bad)
    assert all(x.level == "error" for x in bad) and len(bad) == 4, text
    assert "op 'g': op 'generate' does not support arg 'edit'" in text
    assert "supports backend=hf, not 'vllm'" in text and "reduce=max|mean|last|none, not 'median'" in text
    assert "waves.plan[0]: op 'generate' does not support arg 'poles'" in text
    assert "arg 'max_new_tokens'" not in text            # declared args pass

    O.register_op(O.OpSpec("test_undeclared", gpu=True))   # no accepts: a warning, not an error
    try:
        p = R.validate(load_spec(make_study(tmp_path, gpu_doc(ops=[dict(name="u", op="test_undeclared",
                                                                        args=dict(x=1))]), sid="undeclared",
                                            study_py=None)))
    finally:
        O.OPS.pop("test_undeclared")
    assert [x.level for x in p if x.rule == "ops_support_args"] == ["warning"]

    units_py = STUDY_PY.replace('op="echo"', 'op="record"').replace(
        'args=dict(i=i, wave=k, texts=["t%d" % i])', 'args=dict(label=i, texts=["t"], edit={"L1": [2]})')
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(), units_py, sid="units"))
    r = exp.smoke()                                       # labels pass; a mode arg the op lacks stops the wave
    assert not r["passed"] and "does not support arg 'edit'" in r["error"] and "'label'" not in r["error"]

    missing_py = STUDY_PY.replace('op="echo"', 'op="record"').replace(
        'args=dict(i=i, wave=k, texts=["t%d" % i])', 'args=dict(label=i, layers=[0])')
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(), missing_py, sid="missing"))
    r = exp.smoke()                                       # a unit without an arg the op reads stops the wave
    assert not r["passed"] and "op 'record' needs arg 'texts' or 'inputs'" in r["error"]
    assert R.unit_arg_problems(dict(op="record", args=dict(inputs=[]))) == []


# ------------------------------------------------------------------------------------------------ lifecycle
def test_lifecycle_smoke_run_analyze_report(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc()))
    r = exp.smoke()
    assert r["passed"] and r["spec_hash"] == spec_hash(exp.spec)
    text = exp.lifecycle(LocalCompute())
    assert text.splitlines()[2] == "## Short answer"
    assert "the bar (n_ok >= 1) is met" in text
    a = exp.record.analysis()
    assert a["label"] == "confirmatory" and a["measures"]["n_ok"] == 3 and a["bar"]["met"] is True
    assert exp.record.lock()["locked_hash"]
    assert os.path.exists(os.path.join(exp.raw.root, "study_progress.json"))


def test_waves_are_written_and_hashed_before_sending(tmp_path):
    py = STUDY_PY.replace("n_waves = 1", "n_waves = 3")
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc(), py))
    exp.smoke()
    seen = []

    class Spy(LocalCompute):
        def submit(self, units, raw, **kw):
            seen.append(len(raw.waves()))   # the wave file exists when units are submitted
            return super().submit(units, raw, **kw)
    exp.run(Spy())
    assert seen == [1, 2, 3]
    events = [json.loads(x) for x in open(os.path.join(exp.raw.root, "events.jsonl"))]
    waves = [e for e in events if e["event"] == "wave"]
    assert [w["k"] for w in waves] == [0, 1, 2] and all(len(w["sha256"]) == 64 for w in waves)
    assert len(exp.data().done()) == 9


def test_resume_reuses_waves_and_skips_done_units(tmp_path):
    py = STUDY_PY.replace("n_waves = 1", "n_waves = 2")
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc(), py))
    exp.smoke()

    class Crash(LocalCompute):
        def submit(self, units, raw, on_result=None, should_stop=None):
            u = units[0]
            res, arr = self.api.run(u)
            raw.write_result(u["unit_id"], res, arr)
            raise KeyboardInterrupt("container restart")
    with pytest.raises(KeyboardInterrupt):
        exp.run(Crash())
    first_wave = open(exp.raw.wave_paths()[0]).read()
    sent = []

    class Count(LocalCompute):
        def submit(self, units, raw, **kw):
            sent.extend(u["unit_id"] for u in units)
            return super().submit(units, raw, **kw)
    exp2 = exp_for(tmp_path, exp.record.spec_path)
    exp2.run(Count())
    assert open(exp2.raw.wave_paths()[0]).read() == first_wave       # the wave was reused, not redrawn
    assert "w000_u0000" not in sent and len(sent) == 2 + 3           # the done unit was not sent again
    assert len(exp2.data().done()) == 6


def test_a_study_can_leave_a_unit_of_a_wave_on_disk_unrun_when_a_run_resumes(tmp_path):
    """``Study.skip_unit``: a resumed run sends the pending units of the waves on disk except those the study names; the default skips nothing, the skip is logged as an event, and the
    skipped unit stays pending (no result)."""
    skipping = STUDY_PY + '''
    def skip_unit(self, unit, data):
        return "input unusable" if unit["args"]["i"] == 1 else None
'''
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc(), skipping))
    exp.smoke()
    exp.run(LocalCompute())            # a first run: the study skips unit i=1 from the start
    d = exp.data()
    assert sorted(u["args"]["i"] for u in d.units() if u["status"] == "ok") == [0, 2] and [u["args"]["i"] for u in d.units() if u["status"] == "pending"] == [1]
    ev = [json.loads(line) for line in open(exp.raw.path("events.jsonl"))]
    assert [e["units"] for e in ev if e["event"] == "units_skipped"] == [[dict(unit_id="w000_u0001", why="input unusable")]]
    plain = exp_for(tmp_path, make_study(tmp_path, cpu_doc(), STUDY_PY, sid="plain"))
    plain.smoke()
    plain.run(LocalCompute())
    assert sorted(u["args"]["i"] for u in plain.data().units() if u["status"] == "ok") == [0, 1, 2]       # the default skips nothing


def test_skipped_units_are_handed_to_a_compute_that_can_drop_them_from_its_queue(tmp_path):
    """A compute with ``skip_units`` (the pool one) gets ``{unit_id: why}`` so it can drop units an earlier run queued."""
    skipping = STUDY_PY + '''
    def skip_unit(self, unit, data):
        return "input unusable" if unit["args"]["i"] == 1 else None
'''
    seen = []

    class Recording(LocalCompute):
        def skip_units(self, skipped):
            seen.append(dict(skipped))
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc(), skipping))
    exp.smoke()
    exp.run(Recording())
    assert seen == [{"w000_u0001": "input unusable"}]


def test_health_check_cancels_early(tmp_path):
    doc = cpu_doc(kind="api", cap_usd=1.0, seeds=dict(generation=1, units=1),
                  ops=[dict(name="ep", op="api_agent_episode", args=dict(api_cap_usd=0.5))],
                  generation=dict(max_new_tokens=50, max_turns=3, pilot_longest_message_tokens=20),
                  health=[dict(metric="cut_at_cap_share", max=0.1, after_units=2)])
    py = '''
from studygate.exp.experiment import Experiment


class Study(Experiment):
    def next_units(self, done):
        if done.sent():
            return []
        return [dict(op="api_agent_episode", arm="a", args=dict(model="claude-haiku-5-5", env="file_workspace",
                     task=dict(prompt="hi"), limits=dict(max_turns=3, max_new_tokens=50))) for _ in range(10)]

    def analyze(self, data):
        return dict(measures=dict(n_ok=0))
'''
    sp = make_study(tmp_path, doc, py)
    client = llm.MockClient(reply={"reply": "..."}, stop_reason="max_tokens")
    caller = llm.Caller(str(tmp_path / "calls.jsonl"), 0.5, client=client, pool=1)
    exp = exp_for(tmp_path, sp, caller=caller)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    out = exp.run(LocalCompute(api=ApiCompute(caller)))
    assert out["cancelled"].startswith("health check failed: cut_at_cap_share = 1 > max 0.1 after 2 units")
    assert out["done"] == 2 and out["sent"] == 10      # 8 units never ran
    assert exp.watch()["cancelled"] == out["cancelled"]


def test_spend_cap_cancels(tmp_path):
    doc = cpu_doc(kind="api", cap_usd=0.00003, seeds=dict(units=1), health=[dict(metric="error_share", max=0.9)],
                  measures=[dict(name="n_ok", primary=True), dict(name="grade", evaluator="j")],
                  evaluators=[dict(name="j", kind="llm_judge", model=llm.HAIKU, cap_usd=0.00003,
                                   args=dict(field="echo.texts.0"))])
    sp = make_study(tmp_path, doc)
    client = llm.MockClient(reply={"score": 6, "reason": "ok"}, usage=(100, 20))
    caller = llm.Caller(str(tmp_path / "calls.jsonl"), 1.0, client=client, pool=1)
    exp = exp_for(tmp_path, sp, caller=caller)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    out = exp.run(LocalCompute())
    assert out["cancelled"] and "reached cap_usd" in out["cancelled"]
    assert 0 < out["done"] < 3


# ------------------------------------------------------------------------------------------------ locks
def test_lock_blocks_changes_allows_one_deadline_extension(tmp_path):
    doc = gpu_doc(ops=[dict(name="e", op="echo")])
    sp = make_study(tmp_path, doc)
    exp = exp_for(tmp_path, sp)
    exp.lock()

    def edit(**over):
        d = copy.deepcopy(doc)
        for k, v in over.items():
            d[k] = v
        open(sp, "w").write(json.dumps(d))
        e = exp_for(tmp_path, sp)
        e.record.write_smoke_receipt(dict(spec_hash=spec_hash(e.spec), code_hash=e.code_hash(), passed=True))
        return e
    e = edit(bar=dict(measure="n_ok", rule=">=", threshold=0))
    assert "locked_unchanged" in ids(e.problems("run"))
    assert "locked_unchanged" not in ids(e.problems("run", amend="user: lower the bar"))
    e = edit(hardware=dict(doc["hardware"], max_minutes=75))          # +25%: allowed once, recorded
    assert "locked_unchanged" not in ids(e.problems("run"))
    lock = e.lock()
    assert lock["extensions"] == [dict(at=lock["extensions"][0]["at"], max_minutes_from=60.0, max_minutes_to=75.0)]
    e = edit(hardware=dict(doc["hardware"], max_minutes=90))          # a second extension needs the user
    assert "locked_unchanged" in ids(e.problems("run"))
    e = edit(hardware=dict(doc["hardware"], max_minutes=76))
    assert "locked_unchanged" in ids(e.problems("run"))


# ------------------------------------------------------------------------------------------------ evaluators
def test_llm_judge_uses_direct_calls(tmp_path):
    spec, _ = parse(cpu_doc(evaluators=[dict(name="j", kind="llm_judge", model=llm.HAIKU, cap_usd=1)]))
    client = llm.MockClient(reply={"score": 7, "reason": "clear"})
    caller = llm.Caller(str(tmp_path / "calls.jsonl"), 1.0, client=client, pool=1)
    s = make_evaluator(spec.evaluator("j"), caller=caller)({"text": "hello"})
    assert s.value == 7.0 and s.cost_usd > 0 and s.detail["reason"] == "clear"
    assert client.n == 1 and "batches" not in json.dumps(client.calls)


def test_free_evaluators():
    spec, _ = parse(cpu_doc(evaluators=[dict(name="r", kind="readout", args=dict(path="a.b.1")),
                                        dict(name="t", kind="tests_pass"), dict(name="f", kind="rule")]))
    assert make_evaluator(spec.evaluator("r"))({"a": {"b": [1, 2.5]}}) == Score(2.5, 0.0, {"path": "a.b.1"})
    item = {"episode": {"outcome": {"tests": {"passed": 3, "failed": 1}}}}
    assert make_evaluator(spec.evaluator("t"))(item).value == 0.75
    assert make_evaluator(spec.evaluator("f"), fn=lambda it: len(it))(item).value == 1.0


# ------------------------------------------------------------------------------------------------ agent loop
def test_episode_loop_ends_and_records_thinking():
    pol = AG.ScriptedPolicy(['<think>look first</think> <tool>{"name": "list_files"}</tool>',
                             '<tool>{"name": "write_file", "args": {"path": "a.txt", "text": "hi"}}</tool>',
                             '<tool>{"name": "finish", "args": {"answer": "done"}}</tool>'])
    ep = AG.run_episode(pol, AG.make_env("file_workspace", {}), {"prompt": "go"},
                        dict(max_turns=5, max_new_tokens=100))
    assert ep["end"] == "finished" and ep["n_tool_calls"] == 3 and ep["outcome"]["files"] == {"a.txt": "hi"}
    assert ep["messages"][2]["thinking"] == "look first"
    cut = AG.run_episode(AG.ScriptedPolicy(["word " * 30]), AG.make_env("file_workspace", {}), {},
                         dict(max_turns=5, max_new_tokens=10))
    assert cut["end"] == "cut_at_cap" and cut["cut_at_cap"]


def test_code_sandbox_grades_final_files():
    task = dict(prompt="fix", files={"src/util.py": "def add(a, b):\n    return a - b\n"},
                tests="from util import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    fix = json.dumps({"name": "write_file", "args": {"path": "src/util.py",
                                                     "text": "def add(a, b):\n    return a + b\n"}})
    pol = AG.ScriptedPolicy([f"<tool>{fix}</tool>", '<tool>{"name": "run_tests"}</tool>',
                             '<tool>{"name": "finish"}</tool>'])
    ep = AG.run_episode(pol, AG.make_env("code_sandbox", task), task, dict(max_turns=5, max_new_tokens=200))
    assert ep["end"] == "finished", ep
    assert ep["outcome"]["tests"]["passed"] == 1 and ep["outcome"]["tests"]["failed"] == 0
    assert "1 passed, 0 failed" in ep["tool_calls"][1]["result"]


def test_api_episode_through_mock_client(tmp_path):
    replies = iter([{"reply": '<tool>{"name": "list_files"}</tool>'},
                    {"reply": '<tool>{"name": "finish", "args": {"answer": "ok"}}</tool>'}])
    client = llm.MockClient(reply=lambda p, n: next(replies))
    caller = llm.Caller(str(tmp_path / "c.jsonl"), 1.0, client=client, pool=1)
    res, _ = ApiCompute(caller).run(dict(unit_id="u1", op="api_agent_episode", args=dict(
        model=llm.HAIKU, env="file_workspace", task=dict(prompt="p"), limits=dict(max_turns=4,
                                                                                         max_new_tokens=200))))
    assert res["status"] == "ok" and res["episode"]["end"] == "finished" and res["cost_usd"] > 0


# ------------------------------------------------------------------------------------------------ research freedom
def test_offline_loader_explore_and_followup(tmp_path):
    sp = make_study(tmp_path, cpu_doc())
    exp = exp_for(tmp_path, sp)
    exp.smoke()
    exp.lifecycle(LocalCompute())
    data = Study.load(os.path.dirname(sp), raw=exp.raw.root)      # no lifecycle, no Experiment
    assert len(data.units()) == 3 and {u["arm"] for u in data.units()} == {"a", "b"}
    assert data.results()["w000_u0001"]["echo"]["i"] == 1
    before = open(exp.record.path("results", "analysis.json")).read()
    path, out = explore(data, "count by arm", lambda d: {"by_arm": {a: len(d.units(arm=a)) for a in "ab"}})
    doc = json.load(open(path))
    assert doc["label"] == "exploratory" and doc["by_arm"] == {"a": 2, "b": 1}
    assert open(exp.record.path("results", "analysis.json")).read() == before   # the primary is untouched
    assert "## Exploratory (not pre-registered)" in exp.report()
    # follow-up: inherits the spec, adds one op, runs on the parent's saved outputs
    fp = create_followup(sp, "demo_f1", dict(name="again", op="echo", args=dict(flag=1)))
    with open(os.path.join(os.path.dirname(fp), "study.py"), "w") as fh:
        fh.write("from studygate.exp.experiment import Experiment\n\n\nclass Study(Experiment):\n"
                 "    def analyze(self, data):\n        return dict(measures=dict(n_ok=len(data.done())))\n")
    fe = load_experiment(fp, raw=str(tmp_path / "raw" / "demo_f1"), log=quiet)
    assert fe.spec.question == exp.spec.question and [o.name for o in fe.spec.ops] == ["e", "again"]
    assert R.errors(fe.validate()) == []
    with open(os.path.join(os.path.dirname(sp), "raw.json"), "w") as fh:
        json.dump(dict(local=exp.raw.root), fh)                    # where the parent's raw store lives
    assert fe.smoke()["passed"]
    fe.run(LocalCompute())
    got = Study.load(os.path.dirname(fp), raw=fe.raw.root).units()
    assert len(got) == 3 and got[0]["parent_unit"] == "w000_u0000" and got[0]["args"]["texts"] == ["t0"]


def test_auc_columns_match_shared_auc():
    g = np.random.default_rng(0)
    a, b = g.normal(size=(9, 6)).round(1), g.normal(0.5, size=(7, 6)).round(1)
    got = N.auc_columns(a, b)
    for j in range(6):
        assert got[j] == pytest.approx(stats.auc(a[:, j], b[:, j]))
    top = N.rank_separating(a, b, names=[f"L1/N{j}" for j in range(6)], top=2)
    assert abs(top[0]["auc"] - 0.5) >= abs(top[1]["auc"] - 0.5)
    n1, n2 = N.shuffle_null(a, b, n=50, seed=3), N.shuffle_null(a, b, n=50, seed=3)
    assert n1 == n2 and 0 < n1["p"] <= 1
    assert N.top_attribution([[1, -3], [1, -1]], ["x", "y"])[0] == dict(neuron="y", mean_abs=2.0)


def test_op_registry_matches_host_ops():
    # the built-in ops only: a study's own op (registered when its study.py is imported) lives in its own host file
    gpu = {n for n in O.BUILTIN if O.OPS[n].gpu}
    assert gpu <= O.host_ops(), gpu - O.host_ops()
    assert O.host_ops() - {"echo"} <= gpu


# ------------------------------------------------------------------------------------------------ pool backend
@pytest.fixture
def toy_op(monkeypatch):
    def toy(unit, ctx):
        import time
        time.sleep(float(unit["args"].get("sleep_s", 0.02)))
        return dict(worker=ctx.run_id, i=unit["args"].get("i")), None
    monkeypatch.setitem(O.OPS, "toy", O.OpSpec("toy"))
    monkeypatch.setitem(nm_exp_ops.OPS, "toy", toy)
    yield
    from studygate.infra import gpu_pool_toy as TOY
    for h in list(TOY.ToyBackend.HOSTS.values()):
        h.kill()
    TOY.ToyBackend.HOSTS.clear()


POOL_STUDY = '''
from studygate.exp.experiment import Experiment


class Study(Experiment):
    n_waves, per_wave = 2, 6

    def next_units(self, done):
        k = len(done.raw.waves())
        if k >= self.n_waves:
            return []
        return [dict(op="toy", arm="a", args=dict(i=i), minutes=1) for i in range(self.per_wave)]

    def analyze(self, data):
        return dict(measures=dict(n_ok=len(data.done())))
'''


def pool_compute(tmp_path, max_gpus, schedule, **over):
    from studygate.infra import gpu_pool_toy as TOY
    from studygate.smoke import common
    cfg = common.smoke_config({"job.handler_modules": ["nm_exp_ops"], "job.poll_seconds": 0.05,
                               "job.idle_minutes": 5})
    gate = TOY.CapacityGate(schedule, wait_s=0.2)
    launches = []

    def factory(wid):
        launches.append(wid)
        return TOY.ToyBackend(cfg, str(tmp_path / "sessions"), gate, hourly_usd=0.86, max_minutes=30,
                              handlers={"exp_ops": nm_exp_ops.exp_ops})
    kw = dict(max_gpus=max_gpus, max_usd=100.0, max_minutes=30, hourly_usd=0.86, batch_minutes=2,
              min_work_minutes=1, wait_capacity=0.05, give_up_minutes=0.5, stall_minutes=10, tick_s=0.02,
              open_poll_s=0.01, status_every_s=0.1, net_wait_s=0.01, instance_retry_s=0.05, index_wait_s=2,
              instance_count=lambda: 0, hold_idle_minutes=0.5)
    kw.update(over)
    gate.start()
    return PoolCompute(cfg, factory, kw, log=quiet, poll_s=0.02), launches


@pytest.mark.parametrize("max_gpus", [1, 2])
def test_pool_backend_runs_waves_on_held_gpus(tmp_path, toy_op, max_gpus):
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5)],
                  hardware=dict(gpu_types={"gpu_1x_a10": 0.86}, max_gpus=max_gpus, max_minutes=60,
                                work_minutes_estimate=5))
    sp = make_study(tmp_path, doc, POOL_STUDY.replace("per_wave = 2, 6", "per_wave = 2, 12"))
    exp = exp_for(tmp_path, sp)
    assert R.errors(exp.validate()) == []
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    comp, launches = pool_compute(tmp_path, max_gpus, [0.0] * 4)
    out = exp.run(comp)
    assert out["cancelled"] is None and out["done"] == 24
    data = Study.load(os.path.dirname(sp), raw=exp.raw.root)
    workers = {u["result"]["worker"] for u in data.done()}
    assert all(u["status"] == "ok" for u in data.done())
    if max_gpus == 1:
        assert len(launches) == 1 and len(workers) == 1      # wave 2 reused the GPU held open after wave 1
    else:
        assert len(launches) == 2 and len(workers) == 2
    assert out["summary"]["backend"] == "pool" and out["summary"]["units"]["done"] == 24


def test_pool_backend_early_cancel_writes_stop(tmp_path, toy_op, monkeypatch):
    def flaky(unit, ctx):
        raise RuntimeError("planted")
    monkeypatch.setitem(nm_exp_ops.OPS, "toy", flaky)
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5, after_units=2)])
    sp = make_study(tmp_path, doc, POOL_STUDY.replace("per_wave = 2, 6", "per_wave = 1, 40"))
    exp = exp_for(tmp_path, sp)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    comp, _ = pool_compute(tmp_path, 1, [0.0])
    out = exp.run(comp)
    assert out["cancelled"].startswith("health check failed: error_share = 1")
    assert os.path.exists(os.path.join(exp.raw.root, "STOP"))
    assert out["done"] < 40


def test_pool_health_cancel_cuts_the_running_batch_and_keeps_finished_units(tmp_path, toy_op, monkeypatch):
    """A health cancel used to stop new claims while the batch already on the host ran on. Now the running
    order is cut: the host gets the cut file, finished units are kept, the rest stay unsent, and the host closes."""
    import time as _t

    def slow_then_bad(unit, ctx):
        if unit["args"]["i"] < 2:
            raise RuntimeError("planted")
        _t.sleep(0.1)
        return dict(worker=ctx.run_id, i=unit["args"]["i"]), None
    monkeypatch.setitem(nm_exp_ops.OPS, "toy", slow_then_bad)
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5, after_units=2)])
    sp = make_study(tmp_path, doc, POOL_STUDY.replace("per_wave = 2, 6", "per_wave = 1, 60"))
    exp = exp_for(tmp_path, sp)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    comp, launches = pool_compute(tmp_path, 1, [0.0], batch_minutes=60, cancel_grace_s=5)
    t0 = _t.time()
    out = exp.run(comp)
    assert _t.time() - t0 < 4.5                     # 60 units x 0.1 s would take 6 s; the cut ends it early
    assert out["cancelled"].startswith("health check failed: error_share = 1")
    w = comp.pool.workers["w01"]
    assert w.reason == "cancelled" and w.state == "closed" and w.batches == 1 and len(launches) == 1
    from studygate.host import nm_orders
    assert nm_orders.CUT_NAME in w.hs.sent
    assert os.path.exists(os.path.join(exp.raw.root, "CANCEL"))
    q = comp.pool.queue
    done = [u for u in q.order if q.st[u]["state"] == "done"]
    assert 2 <= len(done) < 60 and q.counts()["failed"] == 0 and q.counts()["claimed"] == 0
    assert all(exp.raw.result(u) is not None for u in done)   # every finished unit's result is in the raw store


def test_exp_adapter_orders():
    ad = ExpAdapter(cfg=None)
    u = dict(unit_id="w000_u0001", op="record", args=dict(texts=["x"]), arm="a", seed=3)
    o = ad.make_order([u])
    from studygate.infra.gpu_pool import part_for
    pf = part_for("w000_u0001")
    assert o["kind"] == "exp_ops" and o["args"]["units"][0]["part"] == pf
    assert ad.unit_results(u) == [pf + ".json", pf + ".npz"]


# ------------------------------------------------------------------------------------------------ fast checks


def test_local_compute_saves_results_as_the_host_does(tmp_path, monkeypatch):
    """A result field the host writer refuses must fail the CPU smoke, not the first paid unit."""
    from studygate.exp.compute import host_roundtrip
    assert host_roundtrip(dict(a=np.float32(1.5), b=np.bool_(True))) == dict(a=1.5, b=True)
    with pytest.raises(TypeError):
        host_roundtrip(dict(a=object()))
    with pytest.raises(ValueError):
        host_roundtrip(dict(a=float("nan")))
    monkeypatch.setattr(nm_exp_ops, "op_echo", lambda unit, ctx: (dict(bad=object()), None))
    from studygate.exp.records import RawStore
    raw = RawStore(str(tmp_path / "r"))
    with pytest.raises(TypeError):
        LocalCompute().submit([dict(unit_id="u0", op="echo", arm="a", args={})], raw)
    assert raw.result("u0") is None


def test_raw_store_reads_are_cached_but_see_changes(tmp_path):
    from studygate.exp.records import RawStore
    raw = RawStore(str(tmp_path / "r"))
    raw.write_wave(0, [dict(unit_id="u0", op="echo")])
    assert len(raw.waves()[0]) == 1
    raw.write_result("u0", dict(status="ok", v=1))
    assert raw.result("u0")["v"] == 1
    raw.write_result("u0", dict(status="ok", v=2))
    assert raw.result("u0")["v"] == 2
    raw.write_wave(0, [dict(unit_id="u0", op="echo"), dict(unit_id="u1", op="echo")])
    assert len(raw.waves()[0]) == 2
    assert raw.result("nope") is None


def test_health_check_is_throttled_but_catches_a_broken_run_at_once(tmp_path):
    sp = make_study(tmp_path, cpu_doc())
    e = exp_for(tmp_path, sp)
    calls = []
    e.check_health = lambda data: calls.append(1)
    state = dict(n=0, last_n=0, last_t=0.0)
    for _ in range(100):
        e.check_health_due(state, None)
    assert len(calls) < 20 and calls[:3] == [1, 1, 1]


INPUT_STUDY = '''
import os

from studygate.exp.experiment import Experiment


class Study(Experiment):
    def check_inputs(self):
        src = os.environ.get("DEMO_SOURCE_RAW", "")
        if not os.path.isdir(src):
            return [f"set DEMO_SOURCE_RAW to the folder of source results; {src!r} is not a folder"]
        return []
'''


def test_validate_names_the_missing_input(tmp_path, monkeypatch, capsys):
    from studygate.exp import cli
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    monkeypatch.setenv("DEMO_SOURCE_RAW", str(tmp_path / "nowhere"))
    spec = make_study(tmp_path, cpu_doc(), INPUT_STUDY, sid="needs_input")
    e = load_experiment(spec, raw=str(tmp_path / "raw"), log=quiet)
    msgs = e.check_inputs()
    assert msgs and "DEMO_SOURCE_RAW" in msgs[0] and "nowhere" in msgs[0]
    rc = cli.cmd_validate(type("A", (), dict(spec=spec))())
    assert rc == 1 and "inputs" in capsys.readouterr().out
    (tmp_path / "there").mkdir()
    monkeypatch.setenv("DEMO_SOURCE_RAW", str(tmp_path / "there"))
    assert e.check_inputs() == []
    assert exp_for(tmp_path, make_study(tmp_path, cpu_doc(), sid="plain")).check_inputs() == []


def test_validate_reports_a_check_inputs_that_crashes(tmp_path, monkeypatch, capsys):
    from studygate.exp import cli
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    crash = INPUT_STUDY.replace('src = os.environ.get("DEMO_SOURCE_RAW", "")', 'raise RuntimeError("planted")')
    spec = make_study(tmp_path, cpu_doc(), crash, sid="crashes")
    rc = cli.cmd_validate(type("A", (), dict(spec=spec))())
    out = capsys.readouterr().out
    assert rc == 1 and "check_inputs failed" in out and "planted" in out


def test_smoke_pool_local_sends_one_unit_per_op_and_reports_failures(tmp_path, toy_op, monkeypatch):
    doc = gpu_doc(ops=[dict(name="t", op="toy")])
    sp = make_study(tmp_path, doc, POOL_STUDY)
    exp = exp_for(tmp_path, sp)
    units = [dict(op="toy", arm="a", args=dict(i=i), minutes=1, wave=0) for i in range(4)]
    comp, _ = pool_compute(tmp_path, 1, [0.0])
    r = exp.smoke_pool_local(units, compute=comp)
    assert r["ok"] and r["kinds"] == ["toy"] and r["n_units"] == 1 and r["error"] is None

    def bad(unit, ctx):
        raise RuntimeError("planted")
    monkeypatch.setitem(nm_exp_ops.OPS, "toy", bad)
    exp2 = exp_for(tmp_path, sp, raw=str(tmp_path / "raw2"))
    comp2, _ = pool_compute(tmp_path, 1, [0.0])
    r2 = exp2.smoke_pool_local(units, compute=comp2)
    assert not r2["ok"] and r2["error"]


def test_window_fits_prompt_rule(tmp_path):
    """A prompt plus the generation cap must fit the engine window. A window of 24,576 with a cap of 16,384 leaves
    8,192 tokens for the prompt; once the longest context passes that, continuations end as too_long."""
    def run(window, prompt=8300):
        gen = dict(max_new_tokens=16384, pilot_longest_message_tokens=7000, max_model_len=window)
        if prompt:
            gen["prompt_tokens"] = prompt
        doc = gpu_doc(ops=[dict(name="gen", op="generate", args={})], generation=gen,
                      health=[dict(metric="cut_at_cap_share", max=0.1)])
        return R.validate(load_spec(make_study(tmp_path, doc, study_py=None, sid=f"w{window}_{prompt}")))
    bad = [x for x in run(24576) if x.rule == "window_fits_prompt"]
    assert len(bad) == 1 and bad[0].level == "error"
    assert not [x for x in run(24576, prompt=6400) if x.rule == "window_fits_prompt"]   # 22,784 fits
    assert not [x for x in run(40960) if x.rule == "window_fits_prompt"]
    warn = [x for x in run(24576, prompt=None) if x.rule == "window_fits_prompt"]
    assert warn and warn[0].level == "warning"
    assert R.window_problem(8192, 16384, 24576) is None
    assert "too_long" in R.window_problem(8193, 16384, 24576)


# ------------------------------------------------------------------------------------------------ test model on a paid GPU
def test_tiny_model_refused_on_paid_gpu_spec(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(models=dict(run=PIN)), sid="tinygpu"))
    bad = [p for p in exp.validate() if p.rule == "no_test_model_on_gpu"]
    assert len(bad) == 1 and "models.run" in str(bad[0]) and "tiny-Qwen3ForCausalLM" in str(bad[0])
    assert bad[0].level == "error"


def test_test_model_patterns():
    for r in ("trl-internal-testing/anything", "x/Tiny-Llama", "x/my_tiny_model", "TRL-Internal-Testing/a"):
        assert R.is_test_model(r), r
    for r in ("Qwen/Qwen3-32B", "Qwen/Qwen3-4B", "x/Qwen3-32B"):
        assert not R.is_test_model(r), r


def test_real_model_and_cpu_spec_pass(tmp_path):
    assert "no_test_model_on_gpu" not in ids(exp_for(tmp_path, make_study(tmp_path, gpu_doc(), sid="realgpu")).validate())
    cpu = cpu_doc(models=dict(run=PIN))
    assert "no_test_model_on_gpu" not in ids(exp_for(tmp_path, make_study(tmp_path, cpu, sid="cpupin")).validate())


def test_any_model_key_is_checked(tmp_path):
    doc = gpu_doc(models=dict(run=REAL, adapter=PIN))
    msg = [str(p) for p in exp_for(tmp_path, make_study(tmp_path, doc, sid="adapter")).validate()
           if p.rule == "no_test_model_on_gpu"]
    assert len(msg) == 1 and "models.adapter" in msg[0]


def test_smoke_and_local_backends_accept_tiny_model(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(models=dict(run=PIN)), sid="tinysmoke"))
    assert not [p for p in exp.problems("validate", test_model_ok=True) if p.rule == "no_test_model_on_gpu"]
    exp.backend = "pool-local"
    assert not [p for p in exp.problems("run", test_model_ok=True) if p.rule == "no_test_model_on_gpu"]
    r = exp.smoke(pool_local=False)
    assert "no_test_model_on_gpu" not in str(r.get("problems"))


def test_run_on_lambda_refuses_tiny_model(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(models=dict(run=PIN)), sid="tinylambda"))
    exp.backend = "lambda"
    with pytest.raises(SpecError) as e:
        exp.run(compute=object())
    assert any(p.rule == "no_test_model_on_gpu" for p in e.value.problems)


def test_host_loads_the_spec_model_unless_the_study_overrides_it(tmp_path):
    """The host loads the spec's models.run (host_overrides sets model.run to model.study); only a Study that sets
    model.run itself in config_overrides can make the host load another model."""
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(models=dict(run=BIG)), sid="nooverride"))
    over = exp.host_overrides()
    assert over["model.run"] == "model.study" and over["model.study"]["repo"] == "Qwen/Qwen3-32B"
    key, pin = exp.host_run_pin()
    assert key == "model.study" and pin["repo"] == "Qwen/Qwen3-32B" and pin["revision"] == BIG["revision"]
    assert not [p for p in exp.validate() if p.rule == "host_model_matches_spec"]


def test_host_model_must_match_spec_model_when_a_study_overrides_it(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(models=dict(run=BIG)), sid="override"))
    exp.config_overrides = {"model.run": "model.default"}
    bad = [p for p in exp.validate() if p.rule == "host_model_matches_spec"]
    assert len(bad) == 1 and "Qwen/Qwen3-4B" in str(bad[0]) and "Qwen/Qwen3-32B" in str(bad[0])
    assert "config_overrides" in str(bad[0])
    exp.config_overrides = {}
    assert not [p for p in exp.validate() if p.rule == "host_model_matches_spec"]


def test_host_model_rule_in_run_mode_and_skipped_locally(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, gpu_doc(models=dict(run=BIG)), sid="override2"))
    exp.config_overrides = {"model.run": "model.default"}
    assert any(p.rule == "host_model_matches_spec" for p in exp.problems("run"))
    assert not any(p.rule == "host_model_matches_spec" for p in exp.problems("run", test_model_ok=True))
    exp.backend = "lambda"
    with pytest.raises(SpecError) as e:
        exp.run(compute=object())
    assert any(p.rule == "host_model_matches_spec" for p in e.value.problems)


def test_a_gpu_study_that_names_no_model_is_told_which_one_the_host_would_load(tmp_path):
    """No rule refuses a gpu spec without models.run, and the host then loads its config's default model. The study
    still validates, but it now carries a warning that names that model, so nobody rents a GPU for the wrong one."""
    from studygate.exp import rules as R
    doc = gpu_doc()
    doc.pop("models")
    exp = exp_for(tmp_path, make_study(tmp_path, doc, sid="nomodel"))
    notes = [p for p in exp.validate() if p.rule == "host_model_matches_spec"]
    assert len(notes) == 1 and notes[0].level == "warning"
    assert "names no models.run" in str(notes[0]) and "Qwen/Qwen3-4B" in str(notes[0])
    assert notes[0] not in R.errors(exp.validate())                      # a warning: it does not stop validate
    assert not [p for p in exp.problems("run", test_model_ok=True) if p.rule == "host_model_matches_spec"]


def test_a_second_smoke_runs_its_units_again_and_sees_a_change(tmp_path):
    """A smoke run once counted the results of an earlier smoke run as done: the second `smoke` ran no unit and still
    wrote "passed", so a broken study or a changed spec could get a passing receipt without ever running."""
    spec = make_study(tmp_path, cpu_doc())
    exp = exp_for(tmp_path, spec)
    first = exp.smoke()
    assert first["passed"] and first["n_units"] > 0
    markers = [os.path.join(exp.raw.path(name), "left_by_the_first_run.txt")      # the folders a smoke run uses
               for name in ("smoke", "smoke_empty", "smoke_pool_local")]
    for m in markers:
        os.makedirs(os.path.dirname(m), exist_ok=True)
        open(m, "w").close()
    again = exp_for(tmp_path, spec).smoke()
    assert again["passed"] and again["n_units"] == first["n_units"]          # it ran its units again
    assert [m for m in markers if os.path.exists(m)] == []                    # each from an empty folder
    # a changed spec gets a receipt only for units that ran under it
    doc = json.loads(open(spec).read())
    doc["question"] = "Does the plumbing still carry every unit through?"
    open(spec, "w").write(json.dumps(doc))
    changed = exp_for(tmp_path, spec)
    r = changed.smoke()
    assert r["passed"] and r["spec_hash"] == spec_hash(changed.spec) != first["spec_hash"] and r["n_units"] > 0
    # break the study: its units can no longer be planned. The next smoke must say so (it once passed on old results)
    code = open(os.path.join(os.path.dirname(spec), "study.py")).read()
    assert "return [dict(" in code
    open(os.path.join(os.path.dirname(spec), "study.py"), "w").write(
        code.replace("return [dict(", "raise RuntimeError('broken study')\n        return [dict("))
    broken = exp_for(tmp_path, spec).smoke()
    assert not broken["passed"] and "broken study" in str(broken["error"])


def test_a_smoke_that_does_not_finish_leaves_no_pass_behind(tmp_path, monkeypatch):
    """A smoke run that is killed (a timeout, Ctrl-C) or dies where nothing catches it once left the earlier receipt in
    place: passed, for the same spec hash, so a paid run would have accepted it for code that had not run."""
    from studygate.exp import cli
    from studygate.exp.experiment import SMOKE_UNFINISHED
    spec = make_study(tmp_path, cpu_doc())
    folder = os.path.dirname(spec)
    exp = exp_for(tmp_path, spec)
    assert exp.smoke()["passed"] and "smoke_passed" not in ids(R.errors(exp.problems("run")))
    good = open(os.path.join(folder, "study.py")).read()
    # the study's units now end the process the way a kill does: `smoke` does not catch it
    open(os.path.join(folder, "study.py"), "w").write(
        good.replace("return [dict(", "raise KeyboardInterrupt()\n        return [dict("))
    killed = exp_for(tmp_path, spec)
    with pytest.raises(KeyboardInterrupt):
        killed.smoke()
    r = killed.record.smoke_receipt()
    assert r["passed"] is False and r["error"] == SMOKE_UNFINISHED and r["spec_hash"] == spec_hash(killed.spec)
    assert "smoke_passed" in ids(R.errors(killed.problems("run")))             # a paid run is refused
    said = [p.message for p in R.errors(killed.problems("run")) if p.rule == "smoke_passed"]
    assert "did not finish" in said[0] and "failed" not in said[0], said       # it says what happened, not "failed: fix it"
    # a good smoke run puts the pass back
    open(os.path.join(folder, "study.py"), "w").write(good)
    assert exp_for(tmp_path, spec).smoke()["passed"]
    # the command marks the receipt before a study's own preparation, which runs before the framework's smoke
    open(os.path.join(folder, "study.py"), "w").write(good + """
    def smoke(self, compute=None, pool_local=False, host_pass_skipped=False):
        raise KeyboardInterrupt()          # the study's own preparation dies before the framework's smoke starts
""")
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    with pytest.raises(KeyboardInterrupt):
        cli.main(["smoke", spec])
    r = exp_for(tmp_path, spec).record.smoke_receipt()
    assert r["passed"] is False and r["error"] == SMOKE_UNFINISHED
