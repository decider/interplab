"""Offline CLI round-trip with a private, revisioned fake Hub."""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from interplab.exp import hf_history as hist
from interplab.exp.records import Study
from interplab.infra import hf_store


@pytest.fixture
def hub(tmp_path, monkeypatch):
    class Hub:
        private = True
        head = "first"
        commits = 0

        def __init__(self):
            self.remote = tmp_path / "hub"
            self.remote.mkdir()

        def repo_info(self, repo, *, repo_type):
            assert repo == "me/history" and repo_type == "dataset"
            return SimpleNamespace(private=self.private, sha=self.head)

        def create_commit(self, repo, *, operations, parent_commit, revision, **kw):
            assert parent_commit == self.head and revision == "main" and self.private
            self.commits += 1
            for src, rel in operations:
                out = self.remote / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(src if isinstance(src, bytes) else Path(src).read_bytes())
            self.head = f"commit-{self.commits}"
            return SimpleNamespace(commit_url=f"https://example.test/{self.head}")

        def entries(self, prefix, revision):
            assert revision == self.head
            path = self.remote / prefix
            return [SimpleNamespace(path=f"{prefix}/{p.name}") for p in path.iterdir() if p.is_dir()] if path.exists() else []

        def download(self, rel, output, *, revision):
            assert revision == self.head
            out = Path(output)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.remote / rel, out)

    fake = Hub()
    monkeypatch.setattr(hf_store, "repo_id", lambda: "me/history")
    monkeypatch.setattr(hf_store, "api", lambda: fake)
    monkeypatch.setattr(hf_store, "download_path", fake.download)
    monkeypatch.setattr(hf_store, "_ops", lambda pairs: pairs)
    monkeypatch.setattr(hist, "_entries", fake.entries)
    return fake


@pytest.fixture
def source(tmp_path):
    study = tmp_path / "original" / "study"
    raw = tmp_path / "original" / "raw"
    study.mkdir(parents=True)
    (study / "study.json").write_text('{"id": "demo"}')
    (study / "RESULTS.md").write_text("A saved result")
    (study / "study.py").write_text("raise RuntimeError('archive never executes study code')")
    (study / ".env").write_text("SENTINEL_NOT_UPLOADED")
    loaded = Study.load(study, raw=raw)
    loaded.raw.write_wave(0, [{"unit_id": "w000_u0000", "op": "demo", "arm": "test"}])
    loaded.raw.write_result("w000_u0000", {"status": "ok", "samples": ["saved text"]},
                            {"capture": np.array([1, 2])})
    (raw / "api_cache.jsonl").write_text("SENTINEL_NOT_UPLOADED")
    return study, raw


def test_cli_restores_into_empty_checkout_with_evicted_capture(tmp_path, hub, source, capsys):
    study, raw = source
    capture, = raw.glob("results/*/*.npz")
    rel = capture.relative_to(raw).as_posix()
    previous = hub.remote / "previous" / rel
    previous.parent.mkdir(parents=True)
    capture.rename(previous)
    (raw / "hf_sync.json").write_text(json.dumps(
        {"prefix": "previous", "files": {rel: dict(hist._file_info(previous), evicted=True, verified=True)}}))
    hist.main(["save", str(study / "study.json"), "demo-1", "--raw", str(raw), "--confirm-upload"])
    capsys.readouterr()
    hist.main(["list"])
    assert json.loads(capsys.readouterr().out) == ["demo-1"]
    manifest_path = hub.remote / hist.ROOT / "demo-1" / hist.INDEX
    files = json.loads(manifest_path.read_text())["files"]
    assert {"study/study.py", "study/.env", "raw/api_cache.jsonl", "raw/hf_sync.json"}.isdisjoint(files)
    shutil.rmtree(study.parent)
    saved = tmp_path / "recovered"
    hist.main(["restore", "demo-1", str(saved)])
    data = Study.load(saved / "study", raw=saved / "raw")
    assert data.transcripts()[0]["samples"] == ["saved text"]
    np.testing.assert_array_equal(data.captures("w000_u0000")["capture"], [1, 2])
    assert (saved / "study" / "RESULTS.md").read_text() == "A saved result"


def test_save_requires_consent_privacy_and_unique_name(hub, source):
    study, raw = source
    with pytest.raises(SystemExit) as error:
        hist.main(["save", str(study), "demo"])
    assert error.value.code == 2
    hub.private = False
    with pytest.raises(PermissionError):
        hist.save(study, "demo", raw=raw)
    hub.private = True
    hist.save(study, "demo", raw=raw)
    with pytest.raises(FileExistsError):
        hist.save(study, "demo", raw=raw)
    assert hub.commits == 1


def test_restore_refuses_corrupt_or_unsafe_archive(tmp_path, hub, source):
    hist.save(source[0], "demo", raw=source[1])
    prefix = hub.remote / hist.ROOT / "demo"
    target = tmp_path / "restored"
    result, = (prefix / "raw" / "results").glob("*/*.json")
    result.write_text("changed")
    with pytest.raises(ValueError, match="failed verification"):
        hist.restore("demo", target)
    assert not target.exists()
    manifest = prefix / hist.INDEX
    doc = json.loads(manifest.read_text())
    doc["files"]["study/../../outside"] = {"size": 0, "sha256": "a" * 64}
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="invalid snapshot entry"):
        hist.restore("demo", target)
    assert not target.exists() and not (tmp_path / "outside").exists()
    target.mkdir()
    with pytest.raises(FileExistsError):
        hist.restore("demo", target)


def test_save_refuses_symlink_and_live_run(hub, source):
    study, raw = source
    (raw / "pool_status.json").write_text(json.dumps({"pid": os.getpid(), "updated": 0}))
    with pytest.raises(ValueError, match="study has stopped"):
        hist.save(study, "demo", raw=raw)
    (raw / "pool_status.json").unlink()
    (study / "lock.json").symlink_to(study / ".env")
    with pytest.raises(ValueError, match="symlink"):
        hist.save(study, "demo", raw=raw)
    assert hub.commits == 0
