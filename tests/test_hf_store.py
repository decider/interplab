"""The results dataset helper (studygate/infra/hf_store.py): the dataset setting, the private-only rule and the dataset
card. No network: ``hf_store.api`` is replaced by a fake client."""
import json
import types

import pytest

pytest.importorskip("huggingface_hub")   # the module builds commit operations with it

from studygate.infra import hf_store  # noqa: E402


@pytest.fixture
def no_settings(tmp_path, monkeypatch):
    """No dataset anywhere: no environment variable and a settings file that does not exist."""
    monkeypatch.delenv("STUDYGATE_HF_DATASET", raising=False)
    monkeypatch.setenv("STUDYGATE_SETTINGS", str(tmp_path / "none.json"))


class FakeApi:
    def __init__(self, private=True, tree=()):
        self.private, self.tree = private, list(tree)
        self.created, self.commits = [], []

    def create_repo(self, rid, repo_type=None, private=None, exist_ok=None):
        self.created.append(dict(rid=rid, repo_type=repo_type, private=private, exist_ok=exist_ok))
        return f"https://example.invalid/datasets/{rid}"

    def repo_info(self, rid, repo_type=None):
        return types.SimpleNamespace(private=self.private)

    def list_repo_tree(self, rid, path_in_repo=None, repo_type=None, recursive=None):
        return iter(self.tree)

    def create_commit(self, rid, repo_type=None, operations=None, commit_message=None):
        self.commits.append(dict(rid=rid, ops=[o.path_in_repo for o in operations], message=commit_message,
                                 sources=[o.path_or_fileobj for o in operations]))
        return types.SimpleNamespace(commit_url="https://example.invalid/commit/abc")


def entry(path, size=10):
    return types.SimpleNamespace(path=path, size=size)


# ------------------------------------------------------------------------------------------------ repo_id
def test_repo_id_refuses_with_a_clear_message_when_no_dataset_is_set(no_settings):
    with pytest.raises(SystemExit) as e:
        hf_store.repo_id()
    msg = str(e.value)
    assert "no results dataset is set" in msg and "hf_dataset" in msg and "settings.json" in msg
    assert "STUDYGATE_HF_DATASET" in msg and "hf_store create" in msg


@pytest.mark.parametrize("bad", ["justaname", "  ", "", "/", "someone/", "/results", "a/b/c"])
def test_repo_id_refuses_a_value_that_is_not_user_slash_name(no_settings, monkeypatch, bad):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", bad)
    with pytest.raises(SystemExit, match="no results dataset is set"):
        hf_store.repo_id()


def test_repo_id_returns_the_environment_setting(no_settings, monkeypatch):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", " someone/results ")
    assert hf_store.repo_id() == "someone/results"


def test_repo_id_returns_the_setting_from_settings_json(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDYGATE_HF_DATASET", raising=False)
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"hf_dataset": "someone/from-file"}))
    monkeypatch.setenv("STUDYGATE_SETTINGS", str(p))
    assert hf_store.repo_id() == "someone/from-file"
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/from-env")           # the environment wins over the file
    assert hf_store.repo_id() == "someone/from-env"


def test_the_module_holds_no_dataset_name():
    src = open(hf_store.__file__).read()
    assert "someone/" not in src and not hasattr(hf_store, "REPO_ID") and not hasattr(hf_store, "REPO")


# ------------------------------------------------------------------------------------------------ create
def test_create_makes_a_private_dataset(no_settings, monkeypatch, capsys):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/results")
    fake = FakeApi(private=True)
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    hf_store.create()
    assert fake.created == [dict(rid="someone/results", repo_type="dataset", private=True, exist_ok=True)]
    assert "private=True" in capsys.readouterr().out


def test_create_refuses_to_go_on_when_the_existing_dataset_is_public(no_settings, monkeypatch):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/results")
    fake = FakeApi(private=False)
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    with pytest.raises(SystemExit) as e:
        hf_store.create()
    assert "PUBLIC" in str(e.value) and "someone/results" in str(e.value)
    assert fake.created[0]["private"] is True          # it only ever asked for a private one
    assert fake.commits == []


def test_create_without_a_dataset_setting_never_calls_the_hub(no_settings, monkeypatch):
    monkeypatch.setattr(hf_store, "api", lambda: pytest.fail("the hub was called without a dataset"))
    with pytest.raises(SystemExit, match="no results dataset is set"):
        hf_store.create()


# ------------------------------------------------------------------------------------------------ the dataset card
def make_dir(tmp_path):
    d = tmp_path / "out"
    (d / "sub").mkdir(parents=True)
    (d / "a.json").write_text("{}")
    (d / "sub" / "b.npz").write_bytes(b"xx")
    return d


def test_upload_dir_adds_the_dataset_card_only_when_the_dataset_has_no_readme(no_settings, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/results")
    d = make_dir(tmp_path)
    fake = FakeApi(tree=[entry("studies/other/results/x.json")])        # files, but no README.md at the top
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    hf_store.upload_dir(str(d), "studies/demo/", "Upload demo")
    [c] = fake.commits
    assert c["rid"] == "someone/results" and c["message"] == "Upload demo"
    assert c["ops"][0] == "README.md" and c["sources"][0] == hf_store.CARD.encode()
    assert sorted(c["ops"][1:]) == ["studies/demo/a.json", "studies/demo/sub/b.npz"]
    assert "private" in hf_store.CARD.lower() and "public" in hf_store.CARD.lower()
    assert "https://example.invalid/commit/abc" in capsys.readouterr().out


def test_upload_dir_leaves_an_existing_readme_alone(no_settings, monkeypatch, tmp_path):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/results")
    d = make_dir(tmp_path)
    fake = FakeApi(tree=[entry("README.md", 300)])
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    hf_store.upload_dir(str(d), "studies/demo", "Upload demo")
    [c] = fake.commits
    assert "README.md" not in c["ops"]
    assert sorted(c["ops"]) == ["studies/demo/a.json", "studies/demo/sub/b.npz"]


def test_the_card_names_no_project_and_no_account():
    card = hf_store.CARD.lower()
    assert card.startswith("---") and "private" in card
    for word in ("factory", "neuron", "@", "http"):
        assert word not in card, word


def test_list_paths_gives_sizes_of_files_only(no_settings, monkeypatch):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/results")
    folder = types.SimpleNamespace(path="studies/demo/results")          # a folder entry has no size
    fake = FakeApi(tree=[folder, entry("studies/demo/results/u1.json", 7), entry("studies/demo/results/u2.npz", 9)])
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    assert hf_store.list_paths("studies/demo/") == {"studies/demo/results/u1.json": 7, "studies/demo/results/u2.npz": 9}


# ------------------------------------------------------------------------------------------------ never to a public dataset
@pytest.fixture
def fresh_check(monkeypatch):
    monkeypatch.setattr(hf_store, "_SEEN_PRIVATE", set())


@pytest.mark.parametrize("upload", ["upload_files", "upload_pairs", "upload_dir"])
def test_no_upload_goes_to_a_public_dataset(no_settings, fresh_check, monkeypatch, tmp_path, upload):
    """`create` makes the dataset private, but a dataset can be made public by hand later: every upload asks first."""
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/results")
    fake = FakeApi(private=False, tree=[entry("README.md")])
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "a.json").write_text("{}")
    args = ((str(tmp_path / "out"), "studies/x", "m") if upload == "upload_dir"
            else ([(str(tmp_path / "out" / "a.json"), "studies/x/a.json")], "m"))
    with pytest.raises(PermissionError) as e:
        getattr(hf_store, upload)(*args)
    assert "PUBLIC" in str(e.value) and "Nothing was uploaded" in str(e.value)
    assert fake.commits == []


def test_a_private_dataset_is_asked_about_once_and_then_uploads_go_through(no_settings, fresh_check, monkeypatch, tmp_path):
    monkeypatch.setenv("STUDYGATE_HF_DATASET", "someone/results")
    fake = FakeApi(private=True)
    asked = []
    real = fake.repo_info
    fake.repo_info = lambda rid, repo_type=None: (asked.append(rid), real(rid, repo_type))[1]
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    (tmp_path / "a.json").write_text("{}")
    for _ in range(3):
        hf_store.upload_pairs([(str(tmp_path / "a.json"), "studies/x/a.json")], "m")
    assert len(fake.commits) == 3 and asked == ["someone/results"]
