"""Stage 1 "cheap holes": the smoke receipt covers the study code, the ledger check covers every paid backend, the key
scan catches secret-looking variables by name, and saved records carry a format version."""
import json

import pytest

from studygate.exp import cli
from studygate.exp.compute import LocalCompute
from studygate.exp.spec import SpecError, load_spec, spec_hash
from studygate.infra import gpu_session
from studygate.ledger import api as LG
from tests.test_exp_caller import lambda_spec
from tests.test_exp_framework import cpu_doc, exp_for, ids, make_study


# ------------------------------------------------------------------------------------------------ 1. code hash
def test_a_study_py_changed_after_smoke_refuses_the_run(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc()))
    rec = exp.smoke()
    assert rec["passed"] and rec["code_hash"] == exp.code_hash()
    assert exp.run(LocalCompute())["done"] == 3
    with open(exp.record.path("study.py"), "a") as f:
        f.write("\n# an edit after smoke\n")
    exp2 = exp_for(tmp_path, exp.record.spec_path)
    with pytest.raises(SpecError) as e:
        exp2.run(LocalCompute())
    assert "smoke_passed" in ids(e.value.problems)
    assert "code" in str(e.value.problems[0]) and "smoke" in str(e.value.problems[0])


def test_a_receipt_without_a_code_hash_is_refused(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc()))
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), passed=True))
    with pytest.raises(SpecError) as e:
        exp.run(LocalCompute())
    assert "no code hash" in str(e.value.problems[0])


def test_an_op_file_change_changes_the_code_hash(tmp_path):
    path = make_study(tmp_path, cpu_doc())
    exp = exp_for(tmp_path, path)
    op = exp.record.path("my_op.py")
    with open(op, "w") as f:
        f.write("X = 1\n")
    exp.op_files = ["my_op.py"]
    before = exp.code_hash()
    assert before != exp_for(tmp_path, path).code_hash()        # the op file is part of the hash
    with open(op, "w") as f:
        f.write("X = 2\n")
    assert exp.code_hash() != before


# ------------------------------------------------------------------------------------------------ 2. ledger for paid backends
@pytest.fixture
def ledger(tmp_path, monkeypatch):
    root = tmp_path / "ledger"
    monkeypatch.setenv("STUDYGATE_LEDGER", str(root))
    return root


def test_every_backend_that_costs_money_gets_the_ledger_check(tmp_path, ledger):
    spec = lambda_spec(tmp_path)
    for backend in ("local", "pool-local", "test"):
        assert cli.ledger_problem(spec, backend) is None
    for backend in ("lambda", "some-future-cloud"):
        assert "ledger is not ready" in cli.ledger_problem(spec, backend), backend
    LG.init("100", root=ledger)
    assert "holds 0.00 USD" in cli.ledger_problem(spec, "some-future-cloud")
    LG.reserve("ledger_demo", "5", root=ledger)
    assert cli.ledger_problem(spec, "some-future-cloud") is None


# ------------------------------------------------------------------------------------------------ 3. secret-looking names
FAKE = "zq9-not-a-real-value-0001"


def fake(n):
    return f"fake{n}-not-a-real-value-{n}{n}{n}"


def test_the_value_of_a_secret_named_variable_is_found(monkeypatch):
    env = {"MY_SERVICE_TOKEN": fake(1), "db_password": fake(2), "SomeCredentialFile": fake(3), "APP_SECRET": fake(4),
           "OTHER_API_KEY": fake(5), "PLAIN_NAME": fake(6), "SHORT_KEY": "short"}
    got = gpu_session.secret_vars([], env)
    assert set(got) == {"MY_SERVICE_TOKEN", "db_password", "SomeCredentialFile", "APP_SECRET", "OTHER_API_KEY"}
    for name, value in got.items():
        msg = gpu_session.text_key_problems("--run", f"python x.py --opt {value}", [], [], env)
        assert msg == [f"--run: holds the value of {name}"] and value not in msg[0]
    assert gpu_session.text_key_problems("--run", f"echo {fake(6)} and short", [], [], env) == []   # name does not look secret


def test_named_variables_still_count_and_files_are_scanned(tmp_path):
    env = {"HF_TOKEN": fake(1), "MY_PRIVATE_SECRET": fake(2)}
    job = tmp_path / "job"
    job.mkdir()
    (job / "a.txt").write_text("fine")
    (job / "b.txt").write_text("x=" + fake(2))
    assert gpu_session.key_problems(str(job), [], ["HF_TOKEN"], env) == ["b.txt: holds the value of MY_PRIVATE_SECRET"]
    big = tmp_path / "big.bin"
    big.write_bytes(b"0" * 100 + fake(2).encode() + b"1" * 100)
    got = gpu_session.file_key_problems(str(big), [], ["HF_TOKEN"], env, chunk=64, overlap=8)
    assert got == ["big.bin: holds the value of MY_PRIVATE_SECRET"]
    assert gpu_session.text_key_problems("--setup", "export A=" + fake(1), [], ["HF_TOKEN"], env) == \
        ["--setup: holds the value of HF_TOKEN"]


def test_launch_key_problems_uses_the_environment(tmp_path):
    env = {"NEW_ACCESS_TOKEN": fake(7)}
    got = gpu_session.launch_key_problems(None, [("--setup", "curl -H " + fake(7))], [], env)
    assert got == ["--setup: holds the value of NEW_ACCESS_TOKEN"]


# ------------------------------------------------------------------------------------------------ 4. format_version
def test_saved_records_carry_a_format_version_and_old_ones_still_read(tmp_path):
    exp = exp_for(tmp_path, make_study(tmp_path, cpu_doc()))
    rec = exp.smoke()
    assert rec["passed"]
    assert exp.record.smoke_receipt()["format_version"] == 1
    exp.run(LocalCompute())
    folder = exp.record.folder
    for name in ("smoke_receipt.json", "lock.json"):
        assert json.load(open(f"{folder}/{name}"))["format_version"] == 1, name
    rows = exp.record.receipts()
    assert rows and all(r["format_version"] == 1 for r in rows)
    # an old file without the field is accepted
    old = json.load(open(f"{folder}/lock.json"))
    del old["format_version"]
    json.dump(old, open(f"{folder}/lock.json", "w"))
    assert exp.record.lock()["locked_hash"] == old["locked_hash"]
    exp.lock()                                     # still usable; rewriting adds the field
    assert exp.record.lock()["format_version"] == 1


def test_ledger_rows_carry_a_format_version_and_old_rows_still_load(tmp_path):
    root = tmp_path / "l"
    LG.init("10", root=root)
    LG.reserve("s", "1", root=root)
    rows = LG.load_rows(root)
    assert rows[0]["format_version"] == 1
    p = next((root / "rows").glob("*.json"))
    row = json.loads(p.read_text())
    del row["format_version"]
    p.write_text(json.dumps(row))
    assert LG.check(root) == [] and LG.reserved_usd("s", root=root) == 1.0
