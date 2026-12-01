"""The gates a study passes before it may run, each branch of each, through the command line where a person meets
them. An audit of the documents' "enforced in code" claims found these branches untested: every key shape the spec
check knows, a smoke receipt for another spec or a failed smoke, an over-cap spec at ``run``, the real-model guard at
``run``, and ``--amend``."""
import json

import pytest

from interplab.exp import cli
from interplab.exp import rules as R
from interplab.exp.compute import LocalCompute
from interplab.exp.spec import SpecError, load_spec, spec_hash
from tests.test_exp_framework import cpu_doc, exp_for, gpu_doc, ids, make_study

KEYS = {    # each built at run time: no file here holds a key
    "anthropic": "sk-ant-" + "a" * 30,
    "openai": "sk-proj-" + "b" * 40,
    "openai-old": "sk-" + "c" * 48,
    "hugging-face": "hf_" + "d" * 34,
    "github": "ghp_" + "e" * 36,
    "github-server": "ghs_" + "f" * 36,
    "github-fine": "github_pat_" + "g" * 30,
    "aws": "AKIA" + "A1B2C3D4E5F6G7H8",
    "google": "AIza" + "h" * 35,
    "slack": "xoxb-" + "1234567890-abcdefghij",
    "generic-secret": "secret_" + "i" * 24,
    "private-key": "-----BEGIN RSA PRIVATE KEY-----",
}
HARMLESS = ["task-detailed_question_number_three_sample_zero_of_the_run", "1cfa9a7208912126459214e8b04321603b3df60c",
            "hf_short", "a risk-averse reading of the brisk-and-long-hyphenated-compound-word-list-of-the-day",
            "the secret_word list", "ghost_writer_for_every_sample_in_this_arm", "a description of the sk-learn api"]


@pytest.mark.parametrize("kind", sorted(KEYS))
def test_a_spec_that_holds_a_known_key_shape_is_refused(tmp_path, kind):
    doc = cpu_doc()
    doc["arms"][0]["params"] = {"note": "see " + KEYS[kind] + " for access"}
    problems = R.validate(load_spec(make_study(tmp_path, doc, study_py=None)))
    assert "no_credentials" in ids(problems), kind
    text = "\n".join(str(p) for p in problems if p.rule == "no_credentials")
    assert KEYS[kind] not in text                                   # the message shows a few characters, never the key


def test_ordinary_text_is_not_taken_for_a_key(tmp_path):
    doc = cpu_doc()
    doc["arms"][0]["params"] = {"notes": HARMLESS}
    assert "no_credentials" not in ids(R.validate(load_spec(make_study(tmp_path, doc, study_py=None))))


def test_run_is_refused_when_the_smoke_receipt_is_for_another_spec_or_a_failed_smoke(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc()))
    exp.record.write_smoke_receipt(dict(spec_hash="0" * 64, passed=True))
    with pytest.raises(SpecError) as e:
        exp.run(LocalCompute())
    assert "smoke_passed" in ids(e.value.problems) and "not this spec" in str(e.value.problems[0])
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=False, error="boom"))
    with pytest.raises(SpecError) as e:
        exp.run(LocalCompute())
    assert "smoke_passed" in ids(e.value.problems) and "the last smoke run failed (boom)" in str(e.value.problems[0])
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    assert exp.run(LocalCompute())["done"] == 3                     # the right receipt lets it run


@pytest.fixture
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERPLAB_EXP_RAW", str(tmp_path / "raw"))
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    return monkeypatch


def with_receipt(tmp_path, doc):
    spec = make_study(tmp_path, doc)
    exp = exp_for(tmp_path, spec)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    return spec


def test_the_run_command_refuses_a_study_whose_worst_case_is_over_its_cap(tmp_path, clean, capsys):
    spec = with_receipt(tmp_path, gpu_doc(cap_usd=0.5, ops=[dict(name="e", op="echo")]))    # worst case 0.86 USD
    assert cli.main(["run", spec, "--backend", "local"]) == 1
    out = capsys.readouterr().out
    assert "refused" in out and "worst_case_under_cap" in out and "above cap_usd 0.50" in " ".join(out.split())


@pytest.mark.parametrize("backend", ["local", "pool-local"])
def test_the_run_command_refuses_a_real_model_on_this_machine_unless_asked(tmp_path, clean, capsys, backend):
    clean.delenv("INTERPLAB_TEST")
    spec = with_receipt(tmp_path, gpu_doc(ops=[dict(name="e", op="echo")]))
    assert cli.main(["run", spec, "--backend", backend]) == 1
    out = capsys.readouterr().out
    assert "refused" in out and "--real-model" in out and "INTERPLAB_TEST=1" in out


def test_a_changed_bar_needs_amend_and_the_words_are_recorded(tmp_path, clean, capsys):
    doc = cpu_doc()
    spec = with_receipt(tmp_path, doc)
    assert cli.main(["run", spec, "--backend", "local"]) == 0
    doc["bar"] = dict(measure="n_ok", rule=">=", threshold=0)
    with open(spec, "w") as fh:
        json.dump(doc, fh)
    exp = exp_for(tmp_path, spec)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    capsys.readouterr()
    assert cli.main(["run", spec, "--backend", "local"]) == 1
    assert "locked_unchanged" in capsys.readouterr().out
    assert cli.main(["run", spec, "--backend", "local", "--amend", "user: lower the bar to 0"]) == 0
    lock = exp_for(tmp_path, spec).record.lock()
    assert [a["words"] for a in lock["amendments"]] == ["user: lower the bar to 0"]


@pytest.fixture
def paid(tmp_path, clean):
    """A real (not test) run on the rented-GPU backend that can never launch: no key is set, the ledger and the warm
    registry live in the temp folder, and the checkout lock is not taken."""
    import contextlib
    clean.delenv("INTERPLAB_TEST")
    clean.setenv("INTERPLAB_LEDGER", str(tmp_path / "ledger"))
    clean.setenv("INTERPLAB_EXP_WARM_REGISTRY", str(tmp_path / "warm.json"))
    clean.setattr(cli.live_lock, "hold", lambda study: contextlib.nullcontext())
    return with_receipt(tmp_path, gpu_doc(ops=[dict(name="e", op="echo")]))      # worst case 0.86 USD


def test_run_and_chain_refuse_a_rented_gpu_without_a_ledger_reservation(tmp_path, paid, capsys):
    from interplab.ledger import api as LG
    launch = ["--backend", "lambda", "--experimental", "--allow-launch", "--wait-capacity", "5"]
    assert cli.main(["run", paid, *launch]) == 1
    assert "refused" in capsys.readouterr().out
    assert cli.main(["chain", paid, *launch]) == 1
    out = capsys.readouterr().out
    assert "ledger is not ready" in out and "refused before anything ran" in out
    LG.init("100", root=tmp_path / "ledger")
    LG.reserve("demo", "0.50", root=tmp_path / "ledger")                         # less than the worst case
    assert cli.main(["run", paid, *launch]) == 1
    out = capsys.readouterr().out
    assert "holds 0.50 USD" in out and "0.86 USD" in out


def test_run_refuses_a_rented_gpu_without_the_approval_flag_or_a_capacity_wait(tmp_path, paid, capsys, monkeypatch):
    from interplab.ledger import api as LG
    monkeypatch.setenv("LAMBDA_CLOUD_API", "fake-not-a-key")                    # past the key check; the flags refuse
    LG.init("100", root=tmp_path / "ledger")
    LG.reserve("demo", "0.86", root=tmp_path / "ledger")
    for flags, word in ((["--wait-capacity", "5"], "--allow-launch"), (["--allow-launch"], "--wait-capacity"),
                        (["--allow-launch", "--wait-capacity", "0"], "--wait-capacity")):
        for keep in ([], ["--no-keep-warm"]):                                   # the warm-host path and the plain one
            with pytest.raises(SystemExit) as e:
                cli.main(["run", paid, "--backend", "lambda", "--experimental", *flags, *keep])
            assert word in str(e.value), (flags, keep, e.value)
    assert not (tmp_path / "raw" / "demo" / "sessions").exists()                 # nothing was started


from tests.test_exp_framework import POOL_STUDY, pool_compute, toy_op      # noqa: E402,F401  (toy_op is a fixture)


def test_spend_at_the_cap_cancels_a_pool_run_and_tells_the_pool(tmp_path, toy_op, monkeypatch):
    """The spend check runs when a unit's result lands. On the GPU pool it must cancel the pool too, not only stop
    sending: the pool path had no such test (the older one covers the local path and API cost only)."""
    import os
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5)])      # cap_usd 5.0
    spec = make_study(tmp_path, doc, POOL_STUDY.replace("per_wave = 2, 6", "per_wave = 1, 40"))
    exp = exp_for(tmp_path, spec)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    comp, _ = pool_compute(tmp_path, 1, [0.0])
    monkeypatch.setattr(type(comp), "accrued_usd", lambda self: 5.0)           # GPU minutes so far add up to the cap
    out = exp.run(comp)
    assert out["cancelled"] and "reached cap_usd" in out["cancelled"]
    assert out["done"] < 40                                                    # the rest never ran
    left = set(os.listdir(exp.raw.root))
    assert left & {"CANCEL", "STOP"}, left                                     # the pool was told, on disk


@pytest.mark.parametrize("argv", [["run", "s.json", "--back", "lambda"], ["run", "s.json", "--no-led"],
                                  ["chain", "s.json", "--backe", "lambda"],
                                  ["interactive", "s.json", "--max-usd", "1", "--max-minutes", "5", "--allow"],
                                  ["warm", "release", "--al"]])
def test_a_cut_short_option_is_an_error_not_a_quiet_match(argv, capsys):
    """`--back lambda` must not be read as `--backend lambda`: a gate that reads the command text would miss it."""
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("change,names", [
    (dict(cap_usd=float("nan")), ["cap_set"]),
    (dict(cap_usd=float("inf")), ["cap_set"]),
    (dict(hardware=dict(gpu_types={"gpu_1x_a10": float("nan")}, max_gpus=1, max_minutes=60, work_minutes_estimate=5)),
     ["worst_case_under_cap"]),
    (dict(hardware=dict(gpu_types={"gpu_1x_a10": -3.0}, max_gpus=1, max_minutes=60, work_minutes_estimate=5)),
     ["worst_case_under_cap"]),
    (dict(hardware=dict(gpu_types={"gpu_1x_a10": 0.86}, max_gpus=1, max_minutes=float("inf"), work_minutes_estimate=5)),
     ["worst_case_under_cap"]),
    (dict(ops=[dict(name="e", op="echo", args=dict(api_cap_usd=-100))]), ["worst_case_under_cap"]),
])
def test_money_numbers_that_are_not_real_amounts_are_refused(tmp_path, change, names):
    """NaN makes every comparison false, and a negative cap lowers the worst case: both once passed `validate`."""
    doc = gpu_doc(ops=[dict(name="e", op="echo")])
    doc.update(change)
    path = make_study(tmp_path, doc, study_py=None)
    with open(path, "w") as fh:
        json.dump(doc, fh)                                            # json.dump writes NaN and Infinity as Python does
    try:
        got = ids(R.errors(R.validate(load_spec(path))))
    except SpecError:
        return                                                        # refused even earlier, when the spec is read
    for name in names:
        assert name in got, (change, got)


def test_the_ledger_gate_refuses_a_worst_case_that_is_not_an_amount(tmp_path, monkeypatch):
    from interplab.ledger import api as LG, gate
    monkeypatch.setenv("INTERPLAB_LEDGER", str(tmp_path / "ledger"))
    LG.init("100", root=tmp_path / "ledger")
    LG.reserve("x", "1.00", root=tmp_path / "ledger")
    assert gate.reservation_problem("x", 1.0) is None and gate.reservation_problem("x", 0.0) is None
    for bad in (float("nan"), float("inf"), -5.0):
        assert "not an amount" in gate.reservation_problem("x", bad)
    assert "holds 1.00 USD" in gate.reservation_problem("x", 2.0)


@pytest.mark.parametrize("flags", [["--max-usd", "0", "--max-minutes", "5"], ["--max-usd", "1", "--max-minutes", "0"]])
def test_interactive_needs_caps_above_zero(tmp_path, clean, capsys, flags):
    spec = with_receipt(tmp_path, gpu_doc(ops=[dict(name="e", op="echo")]))
    assert cli.main(["interactive", spec, *flags]) == 1
    assert "must be numbers above 0" in capsys.readouterr().out


NOT_AMOUNTS = ["nan", "inf", "-inf", "-5", "five"]


@pytest.mark.parametrize("bad", NOT_AMOUNTS)
def test_a_number_option_refuses_what_is_not_an_amount(tmp_path, clean, capsys, bad):
    """Python reads "nan" and "inf" as numbers, and every comparison with NaN is false: `--max-usd nan` once passed an
    over-the-cap check and `--wait-capacity nan` passed "above 0". Each number option now refuses them when it is read,
    on the study command and on the lower-level ones."""
    from interplab.common.cliargs import amount
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        amount(bad)
    assert amount("0") == 0 and amount("2.5") == 2.5
    spec = with_receipt(tmp_path, gpu_doc(ops=[dict(name="e", op="echo")]))
    for argv in (["interactive", spec, "--max-usd=" + bad, "--max-minutes", "5"],
                 ["run", spec, "--backend", "local", "--wait-capacity=" + bad],
                 ["run", spec, "--backend", "local", "--hold-on-fail=" + bad],
                 ["chain", spec, "--wait-capacity=" + bad]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2, argv
    capsys.readouterr()


@pytest.mark.parametrize("bad", NOT_AMOUNTS)
def test_the_pool_and_the_controller_refuse_a_bound_that_is_not_an_amount(tmp_path, capsys, bad):
    """`gpu_pool set-max-usd inf` once removed a running pool's money bound, and `--max-usd nan` gave a pool none."""
    from interplab.infra import attach_controller, gpu_pool
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(SystemExit) as e:
        gpu_pool.main(["set-max-usd", "--work", str(work), "--", bad])
    assert e.value.code == 2 and not (work / "max_usd.json").exists()
    with pytest.raises(SystemExit) as e:
        gpu_pool.main(["run", "--work", str(work), "--adapter", "interplab.infra.gpu_pool_toy:ToyAdapter", "--max-gpus", "1",
                       "--max-usd=" + bad, "--max-minutes", "30", "--backend", "local"])
    assert e.value.code == 2
    import sys
    argv, sys.argv = sys.argv, ["attach_controller", str(work), "all_done", "--max-usd=" + bad]
    try:
        with pytest.raises(SystemExit) as e:
            attach_controller.main()
    finally:
        sys.argv = argv
    assert e.value.code == 2
    capsys.readouterr()


def test_chain_refuses_a_missing_launch_flag_before_any_link_runs(tmp_path, paid, capsys):
    """The pipeline's up-front pass once left the launch flags to the first GPU link's own start, so a chain whose
    first link needs no GPU could run that link and only then be refused."""
    from interplab.ledger import api as LG
    LG.init("100", root=tmp_path / "ledger")
    LG.reserve("demo", "0.86", root=tmp_path / "ledger")
    for flags, word in ((["--wait-capacity", "5"], "--allow-launch"), (["--allow-launch"], "--wait-capacity")):
        assert cli.main(["chain", paid, "--backend", "lambda", "--experimental", *flags]) == 1
        out = capsys.readouterr().out
        assert word in out and "refused before anything ran" in out
    assert not (tmp_path / "raw" / "demo").exists()


def test_chain_refuses_a_rented_gpu_without_the_provider_key_before_any_link_runs(tmp_path, paid, capsys):
    """With the flags and the reservation in place, a missing provider key was only found when the first GPU link
    tried to launch, after earlier links had run. The up-front pass names it now, and never prints a key."""
    from interplab.ledger import api as LG
    LG.init("100", root=tmp_path / "ledger")
    LG.reserve("demo", "0.86", root=tmp_path / "ledger")
    assert cli.main(["chain", paid, "--backend", "lambda", "--experimental", "--allow-launch", "--wait-capacity", "5"]) == 1
    out = capsys.readouterr().out
    assert "LAMBDA_CLOUD_API is not set" in out and "refused before anything ran" in out
    assert not (tmp_path / "raw" / "demo").exists()


def test_run_refuses_a_rented_gpu_without_the_provider_key(tmp_path, paid, capsys):
    """With the flags and the reservation in place, run went on to the GPU pool, which retried every 30 s on a
    KeyError and never said the key was missing. It now refuses up front, names the key and never prints one."""
    from interplab.ledger import api as LG
    LG.init("100", root=tmp_path / "ledger")
    LG.reserve("demo", "0.86", root=tmp_path / "ledger")
    assert cli.main(["run", paid, "--backend", "lambda", "--experimental", "--allow-launch", "--wait-capacity", "5"]) == 1
    out = capsys.readouterr().out
    assert "refused: LAMBDA_CLOUD_API is not set" in out and "interplab.doctor" in out
    assert not (tmp_path / "raw" / "demo").exists()


def host_key_shapes():
    from interplab.common.hostcfg import HOST_CONFIG
    from interplab.host import nm_config
    return nm_config.load(HOST_CONFIG, test=False)["host.key_patterns"]


@pytest.mark.parametrize("kind", sorted(KEYS))
def test_the_launch_check_knows_every_key_shape_the_spec_check_knows(kind):
    """One list of shapes in two places (the spec check and the host config): a shape added to one must reach the
    other, or a key the spec check would refuse could ride to a host in a job file, a command or an upload."""
    from interplab.infra import gpu_session
    got = gpu_session.text_key_problems("--setup", "export X=" + KEYS[kind] + " && run", host_key_shapes(), [], {})
    assert got and all(KEYS[kind] not in line for line in got), kind


def test_the_launch_check_leaves_ordinary_text_and_its_own_config_alone(tmp_path):
    from interplab.common.hostcfg import HOST_CONFIG
    from interplab.infra import gpu_session
    shapes = host_key_shapes()
    for text in HARMLESS:
        assert gpu_session.text_key_problems("--run", text, shapes, [], {}) == [], text
    job = tmp_path / "job"
    job.mkdir()
    (job / "host_config.json").write_bytes(open(HOST_CONFIG, "rb").read())      # the config goes to the host itself
    assert gpu_session.key_problems(str(job), shapes, [], {}) == []


def test_a_smoke_that_skipped_the_host_code_pass_does_not_open_a_rented_gpu(tmp_path, clean, capsys):
    """`smoke --no-pool-local` skips the one pass that runs a unit through the real host code. Its receipt still
    passes for a free run on this machine, and it must not count for a run on a rented GPU."""
    spec = make_study(tmp_path, gpu_doc(ops=[dict(name="e", op="echo")]))
    assert cli.main(["smoke", spec, "--no-pool-local"]) == 0
    capsys.readouterr()
    exp = exp_for(tmp_path, spec)
    receipt = exp.record.smoke_receipt()
    assert receipt["passed"] and receipt["host_pass_skipped"] is True
    free = [p for p in R.errors(exp.problems("run", test_model_ok=True)) if p.rule == "smoke_passed"]
    paid = [p for p in R.errors(exp.problems("run", test_model_ok=False)) if p.rule == "smoke_passed"]
    assert free == [] and len(paid) == 1 and "--no-pool-local" in str(paid[0])
    assert cli.main(["smoke", spec]) == 0                              # the whole smoke: the mark is gone
    capsys.readouterr()
    exp = exp_for(tmp_path, spec)
    assert "host_pass_skipped" not in exp.record.smoke_receipt()
    assert [p for p in R.errors(exp.problems("run", test_model_ok=False)) if p.rule == "smoke_passed"] == []


def test_an_old_lock_with_owner_words_still_prints_in_the_report(tmp_path):
    """Old lock.json files wrote the key owner_words; the report still reads it."""
    spec = with_receipt(tmp_path, cpu_doc())
    exp = exp_for(tmp_path, spec)
    old = dict(at="t", owner_words="old words", from_hash="a" * 12, to_hash="b" * 12)
    exp.record.lock = lambda: dict(amendments=[old], extensions=[])
    assert any("old words" in line for line in exp.amendment_lines())
