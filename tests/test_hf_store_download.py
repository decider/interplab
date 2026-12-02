"""hf_store.download_path leaves one copy at ``dest`` and nothing in the shared HF cache or beside it."""
import os
import sys
import types

import pytest

# huggingface_hub is optional (not in pyproject; interplab/exp/hf_sync.py imports hf_store late for CPU runs without HF),
# and hf_store imports it at module level, so skip cleanly where it is not installed.
pytest.importorskip("huggingface_hub")

from interplab.infra import hf_store  # noqa: E402


def test_download_path_uses_scratch_local_dir(tmp_path, monkeypatch):
    seen = {}

    def fake_download(repo_id, filename, repo_type=None, token=None, local_dir=None, **kw):
        assert local_dir, "must download into a scratch local_dir, not the shared cache"
        seen["local_dir"] = local_dir
        seen["revision"] = kw.get("revision")
        p = os.path.join(local_dir, filename)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(b"payload")
        return p

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    monkeypatch.setenv("HF_TOKEN", "dummy")
    monkeypatch.setenv("INTERPLAB_HF_DATASET", "someone/results")
    dest = tmp_path / "out" / "unit.npz"
    assert hf_store.download_path("prefix/results/u/unit.npz", str(dest)) == str(dest)
    assert dest.read_bytes() == b"payload"
    assert seen["revision"] is None
    hf_store.download_path("prefix/results/u/unit.npz", str(dest), revision="pinned")
    assert seen["revision"] == "pinned"
    assert not os.path.exists(seen["local_dir"])          # scratch folder removed
    assert sorted(os.listdir(dest.parent)) == ["unit.npz"]  # nothing else left beside it


def test_download_path_cleans_up_on_error(tmp_path, monkeypatch):
    def boom(*a, local_dir=None, **kw):
        open(os.path.join(local_dir, "partial"), "wb").write(b"x")
        raise RuntimeError("network")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=boom))
    monkeypatch.setenv("HF_TOKEN", "dummy")
    monkeypatch.setenv("INTERPLAB_HF_DATASET", "someone/results")
    dest = tmp_path / "d" / "f.npz"
    try:
        hf_store.download_path("x/f.npz", str(dest))
    except RuntimeError:
        pass
    assert os.listdir(dest.parent) == []


def test_trim_cache_skips_download_in_flight(tmp_path):
    from interplab.exp import hf_sync
    cache = tmp_path / hf_sync.CACHE_DIR / "results" / "u"
    scratch = cache / ".hfdl-abc" / ".cache"
    scratch.mkdir(parents=True)
    part = scratch / "x.incomplete"
    part.write_bytes(b"partial")
    old = cache / "old.npz"
    old.write_bytes(b"0" * 10)
    hf_sync.trim_cache(str(tmp_path), 0)
    assert part.exists()          # another thread's download is left alone
    assert not old.exists()       # the budget still applies to finished files


def test_download_path_large_file_survives_trim(tmp_path, monkeypatch):
    """A large (xet-style) download writes an ``.incomplete`` file under the scratch folder and takes a while.
    ``trim_cache`` runs meanwhile (budget 0) and must leave it alone, or the final move fails."""
    from interplab.exp import hf_sync
    raw = tmp_path / "raw"
    dest_dir = raw / hf_sync.CACHE_DIR / "results" / "u"
    seen = {}

    def fake_download(repo_id, filename, repo_type=None, token=None, local_dir=None, cache_dir=None, **kw):
        seen["cache_dir"] = cache_dir
        inc = os.path.join(local_dir, ".cache", "huggingface", "download", filename + ".incomplete")
        os.makedirs(os.path.dirname(inc), exist_ok=True)
        with open(inc, "wb") as fh:
            fh.write(b"x" * 1000)
        hf_sync.trim_cache(str(raw), 0)                  # another thread trims mid-download
        assert os.path.exists(inc)
        final = os.path.join(local_dir, filename)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        os.replace(inc, final)
        return final

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    monkeypatch.setenv("HF_TOKEN", "dummy")
    monkeypatch.setenv("INTERPLAB_HF_DATASET", "someone/results")
    dest = dest_dir / "big.npz"
    hf_store.download_path("p/results/u/big.npz", str(dest))
    assert dest.stat().st_size == 1000
    assert seen["cache_dir"] and os.path.dirname(seen["cache_dir"]).startswith(str(dest_dir))   # scoped, removed
    assert sorted(os.listdir(dest_dir)) == ["big.npz"]


def test_trim_cache_removes_stale_scratch(tmp_path):
    from interplab.exp import hf_sync
    cache = tmp_path / hf_sync.CACHE_DIR / "results" / "u"
    old = cache / ".hfdl-old"
    old.mkdir(parents=True)
    (old / "f").write_bytes(b"x")
    t = os.path.getmtime(old / "f") - 7200
    os.utime(old / "f", (t, t))
    os.utime(old, (t, t))
    hf_sync.trim_cache(str(tmp_path), 512)
    assert not old.exists()
