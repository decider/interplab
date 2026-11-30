"""interplab/doctor.py: the setup check reports what is missing, never prints a key's value, and its exit code says
whether the free quickstart can run. No network: the tiny model lookup is patched."""
import json

import pytest

from interplab import doctor as DR

FAKE_KEYS = {"LAMBDA_CLOUD_API": "fake-gpu-key-VALUE-1111", "HF_TOKEN": "hf_fakeTOKENvalue2222",
             "INTERPLAB_ANTHROPIC_KEY": "sk-fake-judge-VALUE-3333"}


@pytest.fixture
def quiet_env(monkeypatch, tmp_path):
    """No key variable, a temp settings file and ledger folder, and a tiny model that is 'in the cache'."""
    for v in list(FAKE_KEYS) + ["INTERPLAB_HF_DATASET", "INTERPLAB_MAX_INSTANCES", "INTERPLAB_LAMBDA_SSH_KEY"]:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("INTERPLAB_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("INTERPLAB_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(DR, "tiny_in_cache", lambda pin: str(tmp_path / "snapshot"))
    return tmp_path


def test_collect_with_the_tiny_model_present_and_no_accounts(quiet_env):
    d = DR.collect()
    assert d["tiny_model"]["in_cache"] is True and d["tiny_model"]["repo"].startswith("trl-internal-testing/")
    assert not [p for p in d["problems"] if "tiny test model" in p]
    assert {n: row["set"] for n, row in d["accounts"].items()} == {k: False for k in FAKE_KEYS}
    assert d["ready"]["quickstart"] is (not d["problems"])
    assert d["ready"]["paid_gpu"] is False and d["ready"]["llm_judges"] is False and d["ready"]["results_upload"] is False
    assert d["ledger"]["initialized"] is False
    assert d["settings"]["max_gpu_instances"] == 2 and d["settings"]["hf_dataset"] == ""


def test_a_missing_tiny_model_is_a_problem_with_the_fix(quiet_env, monkeypatch):
    monkeypatch.setattr(DR, "tiny_in_cache", lambda pin: None)
    d = DR.collect()
    assert d["tiny_model"]["in_cache"] is False
    hits = [p for p in d["problems"] if "tiny test model" in p]
    assert len(hits) == 1 and "python -m interplab.doctor --fetch-tiny" in hits[0]
    assert d["ready"]["quickstart"] is False
    assert "python -m interplab.doctor --fetch-tiny" in DR.render(d)


def test_fetch_tiny_downloads_when_missing_and_reports_a_failure(quiet_env, monkeypatch):
    calls = []
    state = {"cached": False}
    monkeypatch.setattr(DR, "tiny_in_cache", lambda pin: None if not state["cached"] else "/x")

    def fetch(pin):
        calls.append(pin["repo"])
        state["cached"] = True
        return "/downloaded"
    monkeypatch.setattr(DR, "fetch_tiny", fetch)
    d = DR.collect(fetch=True)
    assert calls == ["trl-internal-testing/tiny-Qwen3ForCausalLM"] and d["tiny_model"]["in_cache"] is True
    assert not [p for p in d["problems"] if "tiny test model" in p]
    assert DR.collect(fetch=False)["tiny_model"]["in_cache"] is True and len(calls) == 1      # a plain run never downloads

    def boom(pin):
        raise OSError("offline")
    monkeypatch.setattr(DR, "tiny_in_cache", lambda pin: None)
    monkeypatch.setattr(DR, "fetch_tiny", boom)
    d = DR.collect(fetch=True)
    assert len([p for p in d["problems"] if "tiny test model" in p]) == 1
    assert any("could not be downloaded" in p and "offline" in p for p in d["problems"])


def test_no_key_value_is_in_any_output(quiet_env, monkeypatch, capsys):
    for k, v in FAKE_KEYS.items():
        monkeypatch.setenv(k, v)
    d = DR.collect()
    assert all(row["set"] for row in d["accounts"].values())
    for text in (DR.render(d), json.dumps(d)):
        for k, v in FAKE_KEYS.items():
            assert v not in text, f"the value of {k} was printed"
            assert k in text                                    # the name is shown, only "set" for the value
    for argv in ([], ["--json"]):
        DR.main(argv)
        out = capsys.readouterr()
        for v in FAKE_KEYS.values():
            assert v not in out.out and v not in out.err


def test_readiness_follows_the_variables(quiet_env, monkeypatch):
    monkeypatch.setenv("LAMBDA_CLOUD_API", FAKE_KEYS["LAMBDA_CLOUD_API"])
    r = DR.collect()["ready"]
    assert r["paid_gpu"] is (not DR.collect()["problems"]) and r["results_upload"] is False
    monkeypatch.setenv("HF_TOKEN", FAKE_KEYS["HF_TOKEN"])
    assert DR.collect()["ready"]["results_upload"] is False         # a token alone is not enough: no dataset named
    monkeypatch.setenv("INTERPLAB_HF_DATASET", "someone/private-data")
    d = DR.collect()
    assert d["ready"]["results_upload"] is True and d["settings"]["hf_dataset"] == "someone/private-data"
    monkeypatch.setenv("INTERPLAB_ANTHROPIC_KEY", FAKE_KEYS["INTERPLAB_ANTHROPIC_KEY"])
    assert DR.collect()["ready"]["llm_judges"] is True


def test_ledger_initialized_is_read_from_config_json(quiet_env):
    assert DR.collect()["ready"]["ledger"] is False
    led = quiet_env / "ledger"
    led.mkdir()
    (led / "config.json").write_text(json.dumps({"ceiling_usd": 10, "currency": "USD"}))
    d = DR.collect()
    assert d["ledger"]["initialized"] is True and d["ready"]["ledger"] is True


def test_a_bad_settings_file_is_a_problem_not_a_crash(quiet_env):
    (quiet_env / "settings.json").write_text(json.dumps({"max_gpu_instance": 3}))
    d = DR.collect()
    assert "error" in d["settings"] and any("settings.json is not readable" in p for p in d["problems"])
    assert d["ready"]["quickstart"] is False
    text = DR.render(d)
    assert "To fix" in text and "settings.json is not readable" in text


def test_render_sections_and_what_you_can_do(quiet_env):
    text = DR.render(DR.collect())
    for part in ("Setup check", "Accounts (names only; values are never shown)", "Budget ledger", "What you can do now",
                 "free quickstart", "paid GPU runs", "LLM judges"):
        assert part in text
    assert "not set LAMBDA_CLOUD_API" in text and "python -m interplab.ledger init --ceiling" in text


def test_main_exit_code_is_zero_when_the_quickstart_can_run_else_one(quiet_env, monkeypatch, capsys):
    ok = DR.collect()
    expected = 0 if ok["ready"]["quickstart"] else 1
    assert DR.main([]) == expected
    capsys.readouterr()
    monkeypatch.setattr(DR, "tiny_in_cache", lambda pin: None)
    assert DR.main([]) == 1
    assert "MISSING" in capsys.readouterr().out
    monkeypatch.setattr(DR, "collect", lambda fetch=False, env=None: dict(ok, ready=dict(ok["ready"], quickstart=True)))
    assert DR.main([]) == 0
    monkeypatch.setattr(DR, "collect", lambda fetch=False, env=None: dict(ok, ready=dict(ok["ready"], quickstart=False)))
    assert DR.main([]) == 1


def test_main_json_prints_one_json_document(quiet_env, capsys):
    DR.main(["--json"])
    doc = json.loads(capsys.readouterr().out)
    assert {"python", "packages", "accounts", "ready", "ledger", "settings"} <= set(doc)
