"""``lambda_session.resolve_ssh_key``: which SSH key name a launch request carries. A fake ``api_fn`` stands in for the
account, so nothing is called. No refusal message may hold a key value (neither a private nor a public one)."""
import json

import pytest

from studygate.infra import lambda_session as ls

PUBLIC_KEY_VALUE = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIsecretpublickeybytes"
TOKEN = "tok_0123456789abcdef-never-in-a-message"


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    monkeypatch.delenv("STUDYGATE_LAMBDA_SSH_KEY", raising=False)
    monkeypatch.setenv("STUDYGATE_SETTINGS", str(tmp_path / "settings.json"))     # absent: no setting by default
    monkeypatch.setenv("LAMBDA_CLOUD_API", TOKEN)


class Account:
    """A fake account: ``GET /ssh-keys`` answers its keys (name and public key value, as the provider does)."""

    def __init__(self, names=(), error=None):
        self.names, self.error, self.calls = list(names), error, []

    def __call__(self, method, path, body=None, timeout=60):
        self.calls.append((method, path))
        if self.error:
            raise self.error
        assert (method, path) == ("GET", "/ssh-keys")
        return {"data": [dict(id=f"k{i}", name=n, public_key=PUBLIC_KEY_VALUE) for i, n in enumerate(self.names)]}


def refusal(account):
    with pytest.raises(SystemExit) as e:
        ls.resolve_ssh_key(account)
    msg = str(e.value)
    assert PUBLIC_KEY_VALUE not in msg and "AAAAC3" not in msg and TOKEN not in msg
    return msg


def test_the_environment_setting_wins_and_the_account_is_not_asked(monkeypatch):
    monkeypatch.setenv("STUDYGATE_LAMBDA_SSH_KEY", "chosen-key")
    account = Account(["other-1", "other-2"])
    assert ls.resolve_ssh_key(account) == "chosen-key" and account.calls == []


def test_the_settings_file_wins_and_the_account_is_not_asked(monkeypatch, tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"lambda_ssh_key": "file-key"}))
    account = Account(["other"])
    assert ls.resolve_ssh_key(account) == "file-key" and account.calls == []


def test_the_environment_beats_the_settings_file(monkeypatch, tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"lambda_ssh_key": "file-key"}))
    monkeypatch.setenv("STUDYGATE_LAMBDA_SSH_KEY", "env-key")
    assert ls.resolve_ssh_key(Account()) == "env-key"


def test_the_accounts_only_key_is_used():
    account = Account(["the-only-key"])
    assert ls.resolve_ssh_key(account) == "the-only-key" and account.calls == [("GET", "/ssh-keys")]


def test_a_blank_setting_falls_back_to_the_account(monkeypatch):
    monkeypatch.setenv("STUDYGATE_LAMBDA_SSH_KEY", "  ")
    assert ls.resolve_ssh_key(Account(["the-only-key"])) == "the-only-key"


def test_no_key_on_the_account_is_a_clear_refusal():
    msg = refusal(Account([]))
    assert "no SSH key" in msg and "launch again" in msg


def test_several_keys_and_none_chosen_is_a_clear_refusal():
    msg = refusal(Account(["key-a", "key-b", "key-c"]))
    assert "3 SSH keys" in msg and "lambda_ssh_key" in msg and "STUDYGATE_LAMBDA_SSH_KEY" in msg


def test_several_keys_and_one_chosen_is_not_a_refusal(monkeypatch):
    monkeypatch.setenv("STUDYGATE_LAMBDA_SSH_KEY", "key-b")
    assert ls.resolve_ssh_key(Account(["key-a", "key-b"])) == "key-b"


@pytest.mark.parametrize("error", [RuntimeError(f"Bearer {TOKEN} was refused"), TimeoutError(TOKEN),
                                   OSError(f"{PUBLIC_KEY_VALUE} dropped")])
def test_an_api_error_is_a_clear_refusal_that_repeats_nothing_from_the_error(error):
    msg = refusal(Account(error=error))
    assert "could not read the account's SSH keys" in msg and type(error).__name__ in msg and "lambda_ssh_key" in msg


def test_an_unnamed_key_is_not_counted():
    assert "no SSH key" in refusal(Account([None, ""]))


def test_the_launcher_resolves_the_key_once_and_a_given_key_skips_the_lookup(tmp_path, monkeypatch):
    account = Account(["the-only-key"])
    monkeypatch.setattr(ls, "api", account)
    job = tmp_path / "job"
    job.mkdir()
    L = ls.Launcher(str(tmp_path / "state"), str(job), "", [], 30, ["gpu"])
    assert L.key_name() == "the-only-key" and L.key_name() == "the-only-key" and len(account.calls) == 1
    account2 = Account(["unused"])
    monkeypatch.setattr(ls, "api", account2)
    L2 = ls.Launcher(str(tmp_path / "state2"), str(job), "", [], 30, ["gpu"], ssh_key="given-key")
    assert L2.key_name() == "given-key" and account2.calls == []
