"""Safer defaults of stage 1: paid routes need ``--experimental`` (checked first, before any ledger read or network
call), interactive mode never starts a paid run, a study with data but no lock does not launch, and every amendment
of a locked plan is printed at the top of the report. (Keep-warm and HF upload off by default are tested in
test_exp_warm_default.py and test_exp_hf_sync_warm.py.)"""
import json
import sys

import pytest

from studygate.common import paid
from studygate.core import launch
from studygate.exp import cli
from studygate.exp.spec import spec_hash
from studygate.infra import gpu_pool as GP
from studygate.infra import lambda_session as ls
from studygate.infra import shared_host as SH
from tests.test_exp_framework import cpu_doc, exp_for, make_study

MESSAGE = ("paid GPU routes are experimental, Lambda has no provider-side spending limit we could find, and a dead "
           "laptop leaves the GPU billing; read docs/LIMITS.md, then add --experimental")


@pytest.fixture
def nothing_reachable(tmp_path, monkeypatch):
    """Anything a refused paid command must not touch: the network, the provider API, the ledger, the study files."""
    import socket
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("a refused paid command touched the network, the ledger or a study")
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(ls, "api", boom)
    monkeypatch.setattr(cli, "ledger_problem", boom)
    monkeypatch.setattr(cli, "load_experiment", boom)
    monkeypatch.setenv("STUDYGATE_GPU_BOARD", "off")
    monkeypatch.setenv("STUDYGATE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setenv("STUDYGATE_EXP_WARM_REGISTRY", str(tmp_path / "warm.json"))


LAUNCH_FLAGS = ["--allow-launch", "--wait-capacity", "5"]


def _exp_run(tmp_path):
    return cli.main(["run", "s.json", "--backend", "lambda", *LAUNCH_FLAGS])


def _exp_chain(tmp_path):
    return cli.main(["chain", "a.json", "b.json", "--backend", "lambda", *LAUNCH_FLAGS])


def _core_launch(tmp_path):
    sys.argv = ["launch", "start", "--allow-launch", "--spec", "x.json", "--session", str(tmp_path / "s"),
                "--types", "gpu_1x_a10", "--wait-capacity", "5"]
    return launch.main()


def _lambda_session(tmp_path):
    sys.argv = ["ls", "launch", "--allow-launch", "--job", str(tmp_path), "--state", str(tmp_path / "s"), "--setup", "x",
                "--run", "y", "--done-phase", "all_done", "--types", "gpu_1x_a10"]
    return ls.main()


def _shared_host(tmp_path):
    return SH.main(["start", "--dir", str(tmp_path / "h"), "--max-minutes", "60", "--reserved-usd", "5",
                    "--hourly-usd", "0.86", "--types", "gpu_1x_a10", "--allow-launch", "--wait-capacity", "5"])


def _gpu_pool(tmp_path):
    return GP.main(["run", "--work", str(tmp_path / "w"), "--adapter", "studygate.infra.gpu_pool_toy:ToyAdapter",
                    "--max-gpus", "1", "--max-usd", "5", "--max-minutes", "30", "--hourly-usd", "2",
                    "--backend", "lambda", *LAUNCH_FLAGS])


def _paid_host_dir(tmp_path, kind="lambda"):
    d = tmp_path / "paidhost"
    d.mkdir(exist_ok=True)
    (d / "host.json").write_text(json.dumps(dict(status="open", kind=kind, info=dict(backend=kind, dir=str(d)))))
    return str(d)


def _exp_run_shared_free_backend(tmp_path):
    return cli.main(["run", "s.json", "--backend", "pool-local", "--shared-host", _paid_host_dir(tmp_path),
                     "--allow-launch"])


def _gpu_board_take(tmp_path):
    from studygate.infra import gpu_board
    return gpu_board.main(["take", "--offer", "o1", "--dir", str(tmp_path / "h"), "--reserved-usd", "2", "--step", "X"])


# every entry point that can rent a Lambda GPU; a new one is added here
ENTRY_POINTS = [("exp run --shared-host (paid host, free backend)", _exp_run_shared_free_backend),
                ("gpu_board take", _gpu_board_take), ("exp run", _exp_run), ("exp chain", _exp_chain), ("core.launch start", _core_launch),
                ("lambda_session launch", _lambda_session), ("shared_host start", _shared_host),
                ("gpu_pool run", _gpu_pool)]


@pytest.mark.parametrize("name,call", ENTRY_POINTS, ids=[n for n, _ in ENTRY_POINTS])
def test_every_paid_entry_point_refuses_without_experimental(tmp_path, monkeypatch, capsys, nothing_reachable, name, call):
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    try:
        rc = call(tmp_path)
    except SystemExit as e:
        rc = e.code
    shown = capsys.readouterr().out + str(rc)
    assert rc not in (0, None), name
    assert " ".join(MESSAGE.split()) in " ".join(shown.split()), (name, shown)
    assert not (tmp_path / "s").exists() and not (tmp_path / "w").exists() and not (tmp_path / "h").exists()


def test_the_refusal_text_is_the_shared_one():
    assert paid.REFUSAL == MESSAGE
    assert paid.problem(False) == MESSAGE and paid.problem(True) is None
    with pytest.raises(SystemExit, match="paid GPU routes are experimental"):
        paid.require(False)
    paid.require(True)


def test_the_flag_helper_adds_a_plain_switch():
    import argparse
    ap = argparse.ArgumentParser()
    paid.add_flag(ap)
    assert ap.parse_args(["--experimental"]).experimental is True and ap.parse_args([]).experimental is False


def test_a_local_backend_needs_no_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    spec = _with_receipt(tmp_path, cpu_doc())
    assert cli.main(["run", spec, "--backend", "local"]) == 0


def test_the_core_launcher_hands_the_flag_to_the_session_launcher():
    import inspect
    assert '"launch", "--allow-launch", "--experimental"' in inspect.getsource(launch.start)
    from studygate.infra import gpu_session
    assert '"start", "--allow-launch", "--experimental"' in inspect.getsource(gpu_session)


# ------------------------------------------------------------------------------------------------ interactive mode
def test_interactive_refuses_a_paid_backend_outright(tmp_path, capsys, nothing_reachable):
    rc = cli.main(["interactive", "s.json", "--max-usd", "1", "--max-minutes", "10", "--backend", "lambda"])
    out = " ".join(capsys.readouterr().out.split())
    assert rc == 1 and "refused:" in out and "never starts a paid run" in out


def test_interactive_keeps_working_on_a_free_backend(tmp_path, monkeypatch, capsys):
    import io
    from studygate.exp import compute as CP
    from studygate.exp import explore
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    spec = _with_receipt(tmp_path, cpu_doc(kind="gpu", cap_usd=5.0, hardware=dict(
        gpu_types={"gpu_1x_a10": 0.86}, max_gpus=1, max_minutes=60, work_minutes_estimate=5),
        seeds=dict(units=1), ops=[dict(name="e", op="echo")]))
    made = []

    class FakeInteractive:
        def __init__(self, root, comp, max_usd, max_minutes):
            made.append((comp, max_usd, max_minutes))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(CP, "make_compute", lambda spec, backend, raw=None, **kw: ("compute", backend, kw))
    monkeypatch.setattr(explore, "Interactive", FakeInteractive)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert cli.main(["interactive", spec, "--max-usd", "1", "--max-minutes", "10", "--backend", "pool-local"]) == 0
    [(comp, usd, minutes)] = made
    assert comp[1] == "pool-local" and comp[2]["allow_launch"] is False and (usd, minutes) == (1.0, 10.0)


# ------------------------------------------------------------------------------------------------ a missing lock
def _with_receipt(tmp_path, doc):
    spec = make_study(tmp_path, doc)
    exp = exp_for(tmp_path, spec)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    return spec


@pytest.fixture
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDYGATE_EXP_RAW", str(tmp_path / "raw"))
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    return monkeypatch


def test_a_study_with_data_and_no_lock_does_not_launch(tmp_path, clean, capsys):
    import os
    spec = _with_receipt(tmp_path, cpu_doc())
    assert exp_for(tmp_path, spec).missing_lock_problems() == []             # nothing yet: a first run is fine
    assert cli.main(["run", spec, "--backend", "local"]) == 0
    lock = exp_for(tmp_path, spec).record.path("lock.json")
    assert os.path.exists(lock)
    os.remove(lock)                                                          # the data stays, the lock is gone
    capsys.readouterr()
    assert cli.main(["run", spec, "--backend", "local"]) == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "lock_missing" in out and "lock.json is missing" in out
    assert "git checkout" in out and "clear-test" in out and "fresh study id" in out
    assert not os.path.exists(lock)                                          # no new lock was written
    with pytest.raises(Exception) as e:                                      # the library path refuses as well
        exp_for(tmp_path, spec).run()
    assert "lock_missing" in str(e.value) or "lock.json" in str(e.value)
    assert not os.path.exists(lock)


def test_the_lock_check_runs_before_a_ledger_read_or_a_warm_host(tmp_path, clean, monkeypatch, capsys):
    import os
    spec = _with_receipt(tmp_path, cpu_doc())
    assert cli.main(["run", spec, "--backend", "local"]) == 0
    os.remove(exp_for(tmp_path, spec).record.path("lock.json"))
    monkeypatch.setattr(cli, "ledger_problem", lambda *a, **k: pytest.fail("the ledger was read"))
    monkeypatch.setattr(cli, "_warm_attach", lambda *a, **k: pytest.fail("a warm host was looked at"))
    assert cli.main(["run", spec, "--backend", "local"]) == 1


def test_clear_test_lets_a_test_study_start_again(tmp_path, clean):
    import os
    spec = _with_receipt(tmp_path, cpu_doc())
    assert cli.main(["run", spec, "--backend", "local"]) == 0
    exp = exp_for(tmp_path, spec)
    assert exp.clear_test()
    assert exp_for(tmp_path, spec).missing_lock_problems() == []
    assert not os.path.exists(exp.record.path("lock.json"))


# ------------------------------------------------------------------------------------------------ amendments in the report
def test_every_amendment_is_printed_at_the_top_of_the_report(tmp_path, clean, capsys):
    doc = cpu_doc()
    spec = _with_receipt(tmp_path, doc)
    assert cli.main(["run", spec, "--backend", "local"]) == 0
    assert "Amendments" not in exp_for(tmp_path, spec).report()              # none: nothing is added
    doc["bar"] = dict(measure="n_ok", rule=">=", threshold=0)
    with open(spec, "w") as fh:
        json.dump(doc, fh)
    exp = exp_for(tmp_path, spec)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    assert cli.main(["run", spec, "--backend", "local", "--amend", "user: lower the bar to 0"]) == 0
    doc["bar"] = dict(measure="n_ok", rule=">=", threshold=1)
    with open(spec, "w") as fh:
        json.dump(doc, fh)
    exp = exp_for(tmp_path, spec)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    assert cli.main(["run", spec, "--backend", "local", "--amend", "user: put the bar back"]) == 0
    capsys.readouterr()
    assert cli.main(["report", spec]) == 0
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert lines[0].endswith(": results") and lines[2] == "## Amendments to the locked plan"
    assert text.index("## Amendments to the locked plan") < text.index("## Short answer")
    assert text.index("user: lower the bar to 0") < text.index("user: put the bar back") < text.index("## Short answer")
    assert "2 amendment(s)" in text
    written = open(exp_for(tmp_path, spec).record.path("RESULTS.md")).read()
    assert written.index("user: put the bar back") < written.index("## Short answer")


def test_a_shared_host_record_decides_whether_it_is_paid(tmp_path):
    assert SH.host_is_paid(_paid_host_dir(tmp_path)) is True
    assert SH.host_is_paid(_paid_host_dir(tmp_path, "local")) is False
    assert SH.host_is_paid(str(tmp_path / "nothing")) is False and not (tmp_path / "nothing").exists()


def test_a_paid_shared_host_needs_allow_launch_even_on_a_free_backend(tmp_path, nothing_reachable, capsys):
    rc = cli.main(["run", "s.json", "--backend", "pool-local", "--shared-host", _paid_host_dir(tmp_path),
                   "--experimental"])
    assert rc == 1 and "--allow-launch" in capsys.readouterr().out


def test_the_library_path_refuses_a_paid_shared_host_without_the_flags(tmp_path, nothing_reachable):
    from studygate.exp import compute as CP
    import dataclasses
    spec = dataclasses.replace(exp_for(tmp_path, make_study(tmp_path, cpu_doc())).spec, kind="gpu")
    host = _paid_host_dir(tmp_path)
    with pytest.raises(SystemExit, match="paid GPU routes are experimental"):
        CP.make_compute(spec, "pool-local", None, max_gpus=1, shared_host=host, allow_launch=True)
    with pytest.raises(SystemExit, match="--allow-launch"):
        CP.make_compute(spec, "pool-local", None, max_gpus=1, shared_host=host, experimental=True)


def test_an_emulated_shared_host_needs_no_flag(tmp_path, monkeypatch):
    import dataclasses
    from studygate.exp import compute as CP
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc()))
    spec = dataclasses.replace(exp.spec, kind="gpu")
    monkeypatch.setattr(GP, "step_backend_factory", lambda *a, **k: object())
    CP.make_compute(spec, "pool-local", exp.raw, max_gpus=1, shared_host=_paid_host_dir(tmp_path, "local"),
                    log=lambda *a: None)


def test_interactive_keeps_the_old_paid_flags_as_no_ops(tmp_path, clean, capsys):
    spec = _with_receipt(tmp_path, cpu_doc())
    old = ["--max-usd", "1", "--max-minutes", "5", "--allow-launch", "--wait-capacity", "5", "--max-gpus", "1",
           "--no-ledger"]
    assert cli.main(["interactive", spec, "--backend", "lambda", *old]) == 1
    assert " ".join(cli.INTERACTIVE_PAID_REFUSAL.split()) in " ".join(capsys.readouterr().out.split())
    import io
    clean.setattr(sys, "stdin", io.StringIO(""))
    assert cli.main(["interactive", spec, "--backend", "pool-local", "--no-ledger", "--max-usd", "1",
                     "--max-minutes", "5"]) == 0           # parsed and run (no units sent)


def test_analyze_and_report_on_a_fresh_study_do_not_block_the_first_run(tmp_path, clean, capsys):
    spec = _with_receipt(tmp_path, cpu_doc())
    assert exp_for(tmp_path, spec).earlier_data() == []
    assert cli.main(["report", spec]) == 0
    assert exp_for(tmp_path, spec).record.analysis()                          # the analysis file now exists
    assert exp_for(tmp_path, spec).earlier_data() == []
    assert exp_for(tmp_path, spec).missing_lock_problems() == []
    capsys.readouterr()
    assert cli.main(["run", spec, "--backend", "local"]) == 0


def test_the_lock_missing_text_says_to_copy_only_the_study_files(tmp_path, clean, capsys):
    import os
    spec = _with_receipt(tmp_path, cpu_doc())
    assert cli.main(["run", spec, "--backend", "local"]) == 0
    os.remove(exp_for(tmp_path, spec).record.path("lock.json"))
    capsys.readouterr()
    assert cli.main(["run", spec, "--backend", "local"]) == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "copy only study.json, study.py" in out and "copy the study folder" not in out
