"""interplab/common/settings.py: the user's settings file, the environment variables that win over it, the defaults,
the refusal of an unknown key and the 1..64 bound on GPU instances."""
import json

import pytest

from interplab.common import settings as ST

VARS = ("INTERPLAB_MAX_INSTANCES", "INTERPLAB_HF_DATASET", "INTERPLAB_HF_PREFIX", "INTERPLAB_LAMBDA_SSH_KEY")


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """No settings variable set, and the settings file points at a temp path that does not exist yet."""
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    path = tmp_path / "settings.json"
    monkeypatch.setenv("INTERPLAB_SETTINGS", str(path))
    return path


def test_defaults_without_a_file_or_variables(clean):
    assert not clean.exists()
    assert ST.load() == {}
    assert ST.max_gpu_instances() == 2
    assert ST.hf_dataset() == "" and ST.lambda_ssh_key() == "" and ST.hf_prefix() == "studies"
    assert [ST.source(n) for n in ST.DEFAULTS] == ["default"] * 4


def test_the_settings_path_follows_the_variable_else_the_kit_root(clean, monkeypatch):
    assert ST.path() == str(clean)
    monkeypatch.delenv("INTERPLAB_SETTINGS")
    assert ST.path() == ST.os.path.join(ST.ROOT, "settings.json")


def test_the_file_sets_values(clean):
    clean.write_text(json.dumps({"about": "a note is allowed", "max_gpu_instances": 4, "hf_dataset": " me/private ",
                                 "hf_prefix": "project-a", "lambda_ssh_key": "laptop"}))
    assert ST.max_gpu_instances() == 4
    assert ST.hf_dataset() == "me/private"          # stripped
    assert ST.hf_prefix() == "project-a"
    assert ST.lambda_ssh_key() == "laptop"
    assert {ST.source(n) for n in ST.DEFAULTS} == {"settings.json"}


def test_an_environment_variable_wins_over_the_file(clean, monkeypatch):
    clean.write_text(json.dumps({"max_gpu_instances": 4, "hf_dataset": "file/one"}))
    monkeypatch.setenv("INTERPLAB_MAX_INSTANCES", "3")
    monkeypatch.setenv("INTERPLAB_HF_DATASET", "env/two")
    assert ST.max_gpu_instances() == 3 and ST.hf_dataset() == "env/two"
    assert ST.source("max_gpu_instances") == "environment" and ST.source("hf_dataset") == "environment"
    assert ST.source("lambda_ssh_key") == "default"


def test_an_empty_variable_does_not_win(clean, monkeypatch):
    clean.write_text(json.dumps({"max_gpu_instances": 4}))
    monkeypatch.setenv("INTERPLAB_MAX_INSTANCES", "  ")
    assert ST.max_gpu_instances() == 4 and ST.source("max_gpu_instances") == "settings.json"


def test_a_null_value_in_the_file_falls_back_to_the_default(clean):
    clean.write_text(json.dumps({"max_gpu_instances": None}))
    assert ST.max_gpu_instances() == 2


def test_an_explicit_env_mapping_is_read_instead_of_the_process_environment(clean, monkeypatch):
    monkeypatch.setenv("INTERPLAB_MAX_INSTANCES", "5")
    assert ST.max_gpu_instances({"INTERPLAB_MAX_INSTANCES": "7"}) == 7
    assert ST.max_gpu_instances({}) == 2
    assert ST.source("max_gpu_instances", {}) == "default"


def test_an_unknown_key_is_refused_and_named(clean):
    clean.write_text(json.dumps({"max_gpu_instance": 3}))
    with pytest.raises(ValueError, match="unknown settings") as e:
        ST.load()
    assert "max_gpu_instance" in str(e.value) and "max_gpu_instances" in str(e.value)    # the typo and the known names
    with pytest.raises(ValueError):
        ST.max_gpu_instances()


def test_a_file_that_is_not_an_object_is_refused(clean):
    clean.write_text("[1, 2]")
    with pytest.raises(ValueError, match="one JSON object"):
        ST.load()


@pytest.mark.parametrize("n", [1, 2, 16, 64])
def test_the_bound_accepts_one_to_sixty_four(clean, monkeypatch, n):
    monkeypatch.setenv("INTERPLAB_MAX_INSTANCES", str(n))
    assert ST.max_gpu_instances() == n


@pytest.mark.parametrize("n", ["0", "-1", "65", "100"])
def test_the_bound_refuses_zero_and_more_than_sixty_four(clean, monkeypatch, n):
    monkeypatch.setenv("INTERPLAB_MAX_INSTANCES", n)
    with pytest.raises(ValueError, match="1..64"):
        ST.max_gpu_instances()
    assert ST.HARD_MAX_INSTANCES == 64


def test_the_bound_also_applies_to_the_file(clean):
    clean.write_text(json.dumps({"max_gpu_instances": 80}))
    with pytest.raises(ValueError, match="1..64"):
        ST.max_gpu_instances()


def test_a_value_that_is_not_a_number_is_refused(clean, monkeypatch):
    monkeypatch.setenv("INTERPLAB_MAX_INSTANCES", "many")
    with pytest.raises(ValueError):
        ST.max_gpu_instances()


def test_the_kits_own_settings_file_is_valid(monkeypatch):
    """The settings.json that ships at the kit root loads with no unknown key (the path is the default one)."""
    monkeypatch.delenv("INTERPLAB_SETTINGS", raising=False)
    assert ST.path().endswith("settings.json")
    assert set(ST.load()) <= set(ST.DEFAULTS) | {"about"}


def test_the_upload_folder_is_a_plain_path_and_the_variable_wins(clean, monkeypatch):
    clean.write_text(json.dumps({"hf_prefix": "/project-a/studies/"}))
    assert ST.hf_prefix() == "project-a/studies" and ST.source("hf_prefix") == "settings.json"      # slashes trimmed
    monkeypatch.setenv("INTERPLAB_HF_PREFIX", "kit_test")
    assert ST.hf_prefix() == "kit_test" and ST.source("hf_prefix") == "environment"
    for bad in ("..", "a/../b", "a//b", ".hidden", "a/.git"):
        monkeypatch.setenv("INTERPLAB_HF_PREFIX", bad)
        with pytest.raises(ValueError, match="plain folder path"):
            ST.hf_prefix()
    monkeypatch.setenv("INTERPLAB_HF_PREFIX", "  ")                       # an empty variable is not a setting
    assert ST.hf_prefix() == "project-a/studies"
