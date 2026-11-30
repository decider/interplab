"""The pipeline of studies (studygate/exp/chain.py): every link is checked before anything runs, the chain stops at the
first link that did not pass, and whatever it left warm is closed however it ended."""
import json
import os

import pytest

from studygate.exp import chain as C
from tests.study_copy import copy_study

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MET = dict(primary=dict(name="m", value=0.95), bar=dict(rule=">=", threshold=0.9, met=True), cancelled=None)
MISSED = dict(primary=dict(name="m", value=0.5), bar=dict(rule=">=", threshold=0.9, met=False), cancelled=None)
UNDECIDED = dict(primary=dict(name="m", value=0.5), bar=dict(rule="custom", threshold=None, met=None), cancelled=None)


class Fake:
    """Injected check, run, analyze and release: what a chain did, without a GPU."""

    def __init__(self, analyses=None, exits=None, problems=None, late=None, run_error=None, release_error=None):
        self.analyses, self.exits, self.problems = analyses or {}, exits or {}, problems or {}
        self.late, self.run_error, self.release_error = late or {}, run_error or {}, release_error
        self.calls, self.released = [], None

    def check(self, spec, first):
        self.calls.append(("check", spec, first))
        asked = sum(1 for c in self.calls if c[:2] == ("check", spec))
        return list((self.late if asked > 1 else self.problems).get(spec, []))

    def run(self, spec, last):
        self.calls.append(("run", spec, last))
        if spec in self.run_error:
            raise self.run_error[spec]
        return self.exits.get(spec, 0)

    def analyze(self, spec):
        self.calls.append(("analyze", spec))
        return self.analyses.get(spec, MET)

    def release(self, ran):
        self.released = list(ran)
        if self.release_error:
            raise self.release_error

    def go(self, specs, **kw):
        return C.run_chain(specs, check=self.check, run=self.run, analyze=self.analyze, release=self.release,
                           log=lambda *a: None, **kw)

    def ran(self):
        return [c[1] for c in self.calls if c[0] == "run"]


def verdicts(record):
    return [link["verdict"] for link in record["links"]]


def test_verdict_of_reads_the_exit_code_and_the_bar():
    assert C.verdict_of(0, MET) == "passed"
    assert C.verdict_of(0, MISSED) == "bar_not_met"
    assert C.verdict_of(0, UNDECIDED) == "not_decided"
    assert C.verdict_of(0, None) == "not_decided"
    assert C.verdict_of(2, MET) == "cancelled"          # a cancelled run never passes, whatever its numbers say
    assert C.verdict_of(1, None) == "refused"
    assert set(C.STOP_ALWAYS) < set(C.VERDICTS)


def test_every_link_passes():
    f = Fake()
    r = f.go(["a", "b", "c"])
    assert r["ok"] and r["stopped_at"] is None and verdicts(r) == ["passed"] * 3
    assert f.ran() == ["a", "b", "c"] and f.released == ["a", "b", "c"]
    assert [c for c in f.calls if c[0] == "run"][-1] == ("run", "c", True)       # the last link is told it is last
    assert r["links"][0]["primary"]["value"] == 0.95 and r["links"][0]["run_exit"] == 0


def test_one_refusal_up_front_stops_the_whole_chain_before_anything_runs():
    f = Fake(problems={"b": ["no smoke receipt"]})
    r = f.go(["a", "b", "c"])
    assert not r["ok"] and r["refused_before_start"] == {"b": ["no smoke receipt"]}
    assert f.ran() == [] and f.released is None and r["links"] == []
    # every link was checked, and only the first had its inputs checked at the start
    assert [c[1:] for c in f.calls] == [("a", True), ("b", False), ("c", False)]


def test_a_study_listed_twice_is_refused():
    f = Fake()
    r = f.go(["a", "b", "a"])
    assert not r["ok"] and list(r["refused_before_start"]) == ["a"] and f.calls == []


def test_the_chain_stops_at_the_first_bar_that_is_not_met():
    f = Fake(analyses={"b": MISSED})
    r = f.go(["a", "b", "c"])
    assert not r["ok"] and r["stopped_at"] == 2 and verdicts(r) == ["passed", "bar_not_met", "not_run"]
    assert f.ran() == ["a", "b"] and f.released == ["a", "b"]


def test_a_bar_no_rule_decides_stops_the_chain_too():
    f = Fake(analyses={"a": UNDECIDED})
    r = f.go(["a", "b"])
    assert r["stopped_at"] == 1 and verdicts(r) == ["not_decided", "not_run"] and f.ran() == ["a"]


def test_keep_going_continues_after_a_missed_bar_but_the_chain_is_still_not_ok():
    f = Fake(analyses={"a": MISSED, "b": UNDECIDED})
    r = f.go(["a", "b", "c"], keep_going=True)
    assert verdicts(r) == ["bar_not_met", "not_decided", "passed"] and f.ran() == ["a", "b", "c"]
    assert not r["ok"] and r["stopped_at"] is None and r["keep_going"] is True
    text = "\n".join(C.summary_lines(r))                     # nothing stopped it, so it must not say "stopped at"
    assert "every link ran; not every link passed" in text and "stopped at" not in text


@pytest.mark.parametrize("keep_going", [False, True])
def test_a_cancelled_run_always_stops_the_chain(keep_going):
    f = Fake(exits={"a": 2})
    r = f.go(["a", "b"], keep_going=keep_going)
    assert verdicts(r) == ["cancelled", "not_run"] and r["stopped_at"] == 1 and f.ran() == ["a"]
    assert ("analyze", "a") in f.calls                  # a cancelled run is still analyzed, for the record
    assert f.released == ["a"]


@pytest.mark.parametrize("keep_going", [False, True])
def test_a_refused_run_always_stops_the_chain_and_is_not_analyzed(keep_going):
    f = Fake(exits={"b": 1})
    r = f.go(["a", "b", "c"], keep_going=keep_going)
    assert verdicts(r) == ["passed", "refused", "not_run"] and ("analyze", "b") not in f.calls
    assert f.released == ["a", "b"]


def test_a_crash_in_a_link_is_recorded_and_the_warm_host_is_still_closed():
    f = Fake(run_error={"b": RuntimeError("the pool broke")})
    r = f.go(["a", "b", "c"], keep_going=True)
    assert verdicts(r) == ["passed", "error", "not_run"] and "the pool broke" in r["links"][1]["error"]
    assert f.released == ["a", "b"] and not r["ok"]


def test_ctrl_c_still_closes_what_was_left_warm():
    f = Fake(run_error={"a": KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        f.go(["a", "b"])
    assert f.released == ["a"]


def test_a_later_link_is_checked_again_when_its_turn_comes():
    f = Fake(late={"b": ["inputs: the first study's rows are missing"]})
    r = f.go(["a", "b", "c"])
    assert verdicts(r) == ["passed", "refused", "not_run"] and r["stopped_at"] == 2
    assert f.ran() == ["a"] and f.released == ["a"]
    assert ("check", "b", True) in f.calls              # the second check includes the link's inputs


def test_a_failed_release_is_said_and_recorded_not_raised():
    said = []
    f = Fake(release_error=OSError("the provider did not answer"))
    r = C.run_chain(["a"], check=f.check, run=f.run, analyze=f.analyze, release=f.release, log=said.append)
    assert r["ok"] and "the provider did not answer" in r["release_error"]
    assert any("WARNING" in line and "warm status" in line for line in said)


def test_summary_lines_name_each_link():
    f = Fake(analyses={"b": MISSED})
    text = "\n".join(C.summary_lines(f.go(["a", "b", "c"])))
    assert "1. passed" in text and "2. bar_not_met" in text and "3. not_run" in text and "stopped at link 2" in text
    assert "m = 0.5; bar >= 0.9" in text
    assert "every link passed" in "\n".join(C.summary_lines(Fake().go(["a"])))
    assert "refused before anything ran" in "\n".join(C.summary_lines(Fake(problems={"a": ["x"]}).go(["a"])))


# ------------------------------------------------------------------------------------------------ warm holds
def _hold(root, host, released=None):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "WARM.json"), "w") as fh:
        json.dump(dict(dir=host, kept=True, released=released), fh)


def test_only_the_newest_hold_on_a_host_is_released(tmp_path):
    a, b, c = (str(tmp_path / n) for n in "abc")
    _hold(a, "/hosts/one")            # the first link started the host
    _hold(b, "/hosts/one")            # the second attached to it and renewed the hold
    os.makedirs(c)                    # the third never reached a host
    got = C.warm_holds(["a", "b", "c"], lambda s: str(tmp_path / s), "WARM.json")
    assert got == [("b", b)]


def test_two_hosts_are_both_released_and_a_released_hold_is_skipped(tmp_path):
    a, b, c = (str(tmp_path / n) for n in "abc")
    _hold(a, "/hosts/one")
    _hold(b, "/hosts/two")
    _hold(c, "/hosts/three", released=1700000000.0)      # left by an earlier run of that study, already closed
    got = C.warm_holds(["a", "b", "c"], lambda s: str(tmp_path / s), "WARM.json")
    assert got == [("b", b), ("a", a)]


def test_a_torn_hold_file_is_skipped(tmp_path):
    a = str(tmp_path / "a")
    os.makedirs(a)
    open(os.path.join(a, "WARM.json"), "w").write("{not json")
    assert C.warm_holds(["a"], lambda s: str(tmp_path / s), "WARM.json") == []


# ------------------------------------------------------------------------------------------------ the command
def _copy_demo(tmp_path, name="exp_demo", bar=None, new_id=None):
    """A copy of an example study; ``bar`` and ``new_id`` rewrite the copy's pass bar and id (the bar is the study's
    own to set before data: the tiny test model is noise, so a test picks a bar that noise does or does not meet)."""
    dst = tmp_path / "studies" / (new_id or name)
    copy_study(os.path.join(KIT, "studies", name), dst)
    path = dst / "study.json"
    if bar is not None or new_id:
        doc = json.loads(path.read_text())
        if bar is not None:
            doc["bar"]["threshold"] = bar
        if new_id:
            doc["id"] = new_id
        path.write_text(json.dumps(doc, indent=2))
    return str(path)


def test_the_command_refuses_a_chain_with_no_smoke_receipt(tmp_path, monkeypatch, capsys):
    from studygate.exp import cli
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    spec = _copy_demo(tmp_path)
    assert cli.main(["chain", spec, "--backend", "local"]) == 1
    out = capsys.readouterr().out
    assert "smoke_passed" in out and "refused before anything ran" in out
    assert not os.path.exists(tmp_path / "raw" / "exp_demo")          # nothing ran
    records = os.listdir(tmp_path / "raw" / "chains")
    assert len(records) == 1 and json.load(open(tmp_path / "raw" / "chains" / records[0]))["links"] == []


def test_the_command_does_not_tell_the_last_link_to_drop_the_warm_host(tmp_path, monkeypatch):
    """`run --no-keep-warm` would not attach to the warm host the link before left: the chain closes the host itself."""
    from studygate.exp import cli
    seen = []
    monkeypatch.setattr(C, "link_problems", lambda *a, **k: [])
    monkeypatch.setattr("studygate.exp.experiment.Experiment.do_analyze", lambda self: MET, raising=False)
    real_main = cli.main

    def fake_main(argv):
        if argv[0] == "run":
            seen.append(list(argv))
            return 0
        return real_main(argv)
    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    one, two = _copy_demo(tmp_path, new_id="demo_one"), _copy_demo(tmp_path, new_id="demo_two")
    rc = real_main(["chain", one, two, "--backend", "lambda", "--experimental", "--allow-launch", "--wait-capacity", "20",
                    "--no-ledger", "--keep-warm", "20"])
    assert rc == 0 and [a[1] for a in seen] == [one, two]
    for argv in seen:                       # keep-warm is off unless asked for; asked for, every link gets it, the last too
        assert "--no-keep-warm" not in argv and argv[argv.index("--keep-warm") + 1] == "20.0"
        assert argv[2:4] == ["--backend", "lambda"] and "--allow-launch" in argv and "--no-ledger" in argv
        assert "--experimental" in argv
        assert argv[argv.index("--wait-capacity") + 1] == "20.0"


# slow
def test_the_command_runs_a_chain_on_this_machine(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from studygate.exp import cli
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    easy, hard = _copy_demo(tmp_path, bar=0.0, new_id="demo_easy"), _copy_demo(tmp_path, bar=1.01, new_id="demo_hard")
    last = _copy_demo(tmp_path, bar=0.0, new_id="demo_last")
    for spec in (easy, hard, last):
        assert cli.main(["smoke", spec]) == 0
    capsys.readouterr()
    # a bar any result meets, then a bar no result can meet: the chain runs both and stops there
    assert cli.main(["chain", easy, hard, last, "--backend", "local"]) == 3
    out = capsys.readouterr().out
    assert "chain: link 1 passed" in out and "chain: link 2 bar_not_met" in out and "stopped at link 2" in out
    folder = tmp_path / "raw" / "chains"
    record = json.load(open(folder / sorted(os.listdir(folder))[-1]))
    assert [link["verdict"] for link in record["links"]] == ["passed", "bar_not_met", "not_run"]
    assert record["links"][0]["bar"]["met"] is True and record["links"][1]["bar"]["met"] is False
    assert not record["ok"] and record["stopped_at"] == 2
    assert not os.path.exists(tmp_path / "raw" / "demo_last" / "waves")       # the third study never ran
    # one study alone, with a bar it meets: every link passed
    assert cli.main(["chain", easy, "--backend", "local"]) == 0
    assert "every link passed" in capsys.readouterr().out


def test_a_refusal_raised_deep_in_a_run_is_recorded_as_refused(tmp_path, monkeypatch, capsys):
    """`run --backend lambda` without --allow-launch ends with SystemExit(message): the chain records the link as
    refused, writes its record and stops, instead of dying without a summary."""
    from studygate.exp import cli
    monkeypatch.setattr(C, "link_problems", lambda *a, **k: [])
    real_main = cli.main

    def fake_main(argv):
        if argv[0] == "run":
            raise SystemExit("a lambda launch needs --allow-launch and --wait-capacity <minutes>")
        return real_main(argv)
    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    one, two = _copy_demo(tmp_path, new_id="demo_one"), _copy_demo(tmp_path, new_id="demo_two")
    assert real_main(["chain", one, two, "--backend", "lambda", "--experimental", "--no-ledger"]) == 3
    out = capsys.readouterr().out
    assert "needs --allow-launch" in out and "1. refused" in out and "2. not_run" in out and "stopped at link 1" in out
    folder = tmp_path / "raw" / "chains"
    record = json.load(open(folder / os.listdir(folder)[0]))
    assert [link["verdict"] for link in record["links"]] == ["refused", "not_run"] and record["links"][0]["run_exit"] == 1


# ------------------------------------------------------------------------------------------------ money after a chain
BILL = dict(dir="/x/runs/exp/study_a/warm_host", started_by="study_a", type="gpu_1x_a10", hourly_usd=1.29, closed=True,
            total_minutes=20.0, total_usd=0.43, studies=dict(study_a=dict(seconds=60.0, usd=0.0215),
                                                             study_b=dict(seconds=600.0, usd=0.215)),
            overhead_usd=0.1935, overhead_seconds=540.0)


def test_the_host_overhead_goes_to_the_study_that_started_the_host():
    plan = C.settle_plan(dict(study_a=0.0215, study_b=0.2201), [BILL])          # study_b's receipts hold 0.0051 of API calls
    assert plan["settle"] == dict(study_a=0.215, study_b=0.2201)
    assert plan["host_overhead"] == dict(study_a=0.1935) and plan["receipts"] == dict(study_a=0.0215, study_b=0.2201)
    assert plan["total_usd"] == pytest.approx(0.43 + 0.0051)                     # the whole host bill plus the API calls
    text = "\n".join(C.money_lines(plan))
    assert "settle --step study_a --usd 0.2150" in text and "its receipts 0.0215 + the host's boot, idle and close 0.1935" in text
    assert "settle --step study_b --usd 0.2201" in text and "total 0.4351 USD" in text
    assert "may still be up" not in text


def test_without_a_closed_host_the_plan_says_the_bill_is_not_complete():
    plan = C.settle_plan(dict(study_a=0.0215), [])
    assert plan["settle"] == dict(study_a=0.0215) and plan["host_overhead"] == {} and plan["hosts"] == []
    assert "a warm host may still be up" in "\n".join(C.money_lines(plan))
    assert "a warm host may still be up" in "\n".join(C.money_lines(C.settle_plan(dict(study_a=0.1), [BILL]), leave_warm=True))


def test_a_host_started_by_a_study_outside_the_chain_adds_no_overhead_to_the_links():
    other = dict(BILL, started_by="earlier_study")
    plan = C.settle_plan(dict(study_b=0.2201), [other])
    assert plan["settle"] == dict(study_b=0.2201) and plan["host_overhead"] == {}


def test_host_bill_reads_the_shared_hosts_split_and_names_who_started_it():
    from studygate.exp import compute as CP

    class Host:
        def receipts(self, write=True):
            assert write is False
            return dict(dir="/x/runs/exp/study_a/warm_host", closed=True, hourly_usd=0.69, type="gpu_1x_rtx6000",
                        total_seconds=900.0, total_usd=0.1725,
                        studies=dict(study_a=dict(seconds=46.0, usd=0.0088, slots=["s0001"]),
                                     study_b=dict(seconds=300.0, usd=0.0575, slots=["s0002"])),
                        shared_idle=dict(seconds=554.0, usd=0.1062))
    bill = CP.host_bill(Host())
    assert bill["started_by"] == "study_a" and bill["total_minutes"] == 15.0 and bill["total_usd"] == 0.1725
    assert bill["studies"] == dict(study_a=dict(seconds=46.0, usd=0.0088), study_b=dict(seconds=300.0, usd=0.0575))
    assert bill["overhead_usd"] == 0.1062
    lines = CP.bill_lines(bill)
    assert "15 min of gpu_1x_rtx6000 at 0.69 USD/h = 0.1725 USD" in lines[0] and "upper bound" in lines[0]
    assert any("study_b: 300 s on the host = 0.0575 USD" in line for line in lines)
    assert "add it to the study that started the host (study_a)" in lines[-1]

    class Broken:
        def receipts(self, write=True):
            raise OSError("no receipt")
    assert CP.host_bill(Broken()) is None

    class Unknown:
        def receipts(self, write=True):
            return dict(dir="/x", total_usd=None)
    assert CP.host_bill(Unknown()) is None


def test_the_record_path_is_shown_from_the_current_folder_when_it_lies_inside(tmp_path):
    """The tutorial quotes `chain record: runs/exp/chains/chain_<time>.json`: the path a person sees from the kit root."""
    inside = tmp_path / "runs" / "exp" / "chains" / "chain_x.json"
    assert C.shown_path(str(inside), cwd=str(tmp_path)) == os.path.join("runs", "exp", "chains", "chain_x.json")
    other = tmp_path.parent / "elsewhere" / "chain_x.json"
    assert C.shown_path(str(other), cwd=str(tmp_path)) == str(other)


def test_a_chain_on_a_paid_backend_needs_experimental_before_anything_else(tmp_path, monkeypatch, capsys):
    from studygate.exp import cli
    monkeypatch.setattr(C, "link_problems", lambda *a, **k: pytest.fail("no check may run before the flag is checked"))
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    one = _copy_demo(tmp_path, new_id="demo_one")
    assert cli.main(["chain", one, "--backend", "lambda", "--allow-launch", "--wait-capacity", "20"]) == 1
    out = capsys.readouterr().out
    assert "paid GPU routes are experimental" in out and "docs/LIMITS.md" in out and "--experimental" in out
    assert not os.path.exists(tmp_path / "raw" / "chains")
