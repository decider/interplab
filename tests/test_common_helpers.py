"""Pins the shared helpers in ``studygate/common``: seeded streams, design files, the host config builder, JSON writes.

The reference functions below are plain re-statements of the behavior each helper must keep. Seeded streams and
design hashes must stay bit-identical: earlier draws and recorded design hashes depend on them.
"""
import copy
import hashlib
import json
import os
import random

import pytest

from studygate.common import design as D, io, seeds
from studygate.common.hostcfg import HOST_CONFIG, build_cfg
from studygate.host import nm_config, nm_orders
from studygate.host.nm_ids import new_run_id

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------------------- the reference (reference)
def ref_rng_plain_seed(seed, *parts):
    return random.Random(f"{seed}:" + ":".join(str(p) for p in parts))


def ref_rng_int_seed(seed, *parts):
    return random.Random(f"{int(seed)}:" + ":".join(str(p) for p in parts))


def ref_design_replace(path, tiny):
    with open(path) as f:
        d = json.load(f)
    if tiny:
        for k, v in d.get("tiny", {}).items():
            if k != "about":
                d[k] = copy.deepcopy(v)
        d["tiny_applied"] = True
    d.pop("tiny", None)
    return d


def _old_merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _old_merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)


def ref_design_merge(path, tiny, skip=("about",)):
    with open(path) as f:
        d = json.load(f)
    t = d.pop("tiny")
    if tiny:
        _old_merge(d, {k: v for k, v in t.items() if k not in skip})
    return d


def ref_design_update(path, tiny):
    with open(path) as f:
        d = json.load(f)
    t = d.pop("tiny")
    if tiny:
        d.update({k: v for k, v in t.items() if k != "about"})
    return d


def ref_design_merge_marked(path, tiny):
    with open(path) as f:
        d = json.load(f)
    t = d.pop("tiny")
    if tiny:
        _old_merge(d, {k: v for k, v in t.items() if k != "about"})
        d["tiny_applied"] = True
    return d


def ref_write_json_bare(path, doc):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def old_shares_run(text_ids, context_ids_list, n):
    if len(text_ids) < n:
        return False
    runs = {tuple(text_ids[i:i + n]) for i in range(len(text_ids) - n + 1)}
    return any(tuple(c[i:i + n]) in runs for c in context_ids_list for i in range(len(c) - n + 1))


# --------------------------------------------------------------------------------------- seeded streams
def test_rng_streams_are_pinned():
    # values recorded before the helper was shared
    assert seeds.rng(20261107, "x", 3).random() == 0.7055919401138866
    assert seeds.rng("7", "a").getrandbits(64) == 10999970961348719153
    assert seeds.rng(7.0, "a", int_seed=True).getrandbits(64) == 10999970961348719153
    assert seeds.rng(7.0, "a").getrandbits(64) == 2048227801723248386      # "7.0:a": the seed is used as given
    assert seeds.plain_rng("20260101").getrandbits(64) == 206357600918476289


@pytest.mark.parametrize("seed,parts", [(20261107, ("x", 3)), ("7", ("a",)), (7.0, ("a", "b")), (5, ()),
                                        (123, ("pole", "L3/N7:pos", 0))])
def test_rng_matches_the_reference(seed, parts):
    assert seeds.rng(seed, *parts).getrandbits(128) == ref_rng_plain_seed(seed, *parts).getrandbits(128)
    assert seeds.rng(seed, *parts, int_seed=True).getrandbits(128) == ref_rng_int_seed(seed, *parts).getrandbits(128)
    assert seeds.plain_rng(seed).getrandbits(128) == random.Random(int(seed)).getrandbits(128)


# --------------------------------------------------------------------------------------- designs
def test_design_sha256_is_the_file_hash(fixture_design):
    with open(fixture_design, "rb") as f:
        assert D.design_sha256(fixture_design) == hashlib.sha256(f.read()).hexdigest()


@pytest.fixture
def fixture_design(tmp_path):
    p = tmp_path / "design.json"
    p.write_text(json.dumps({"seed": 1, "n": 100, "sessions": {"types": ["a"], "hourly_usd": 2.0},
                             "tiny": {"about": "smoke", "n": 3, "sessions": {"types": ["cpu"]}, "extra": [1]}}))
    return str(p)


def test_relax_modes(fixture_design):
    assert D.load_design(fixture_design, False, relax="merge") == {"seed": 1, "n": 100, "sessions": {
        "types": ["a"], "hourly_usd": 2.0}}
    assert D.load_design(fixture_design, True, relax="merge") == {"seed": 1, "n": 3, "extra": [1], "sessions": {
        "types": ["cpu"], "hourly_usd": 2.0}}
    assert D.load_design(fixture_design, True, relax="update") == {"seed": 1, "n": 3, "extra": [1], "sessions": {
        "types": ["cpu"]}}
    assert D.load_design(fixture_design, True, relax="replace") == {"seed": 1, "n": 3, "extra": [1], "sessions": {
        "types": ["cpu"]}, "tiny_applied": True}
    assert D.load_design(fixture_design, False, relax="replace") == D.load_design(fixture_design, False)
    assert "tiny" in D.load_design(fixture_design, True, relax=None)
    with pytest.raises(ValueError):
        D.load_design(fixture_design, relax="deep")


def test_relax_modes_match_the_reference(fixture_design):
    for tiny in (False, True):
        assert D.load_design(fixture_design, tiny, relax="replace") == ref_design_replace(fixture_design, tiny)
        assert D.load_design(fixture_design, tiny, relax="merge") == ref_design_merge(fixture_design, tiny)
        assert D.load_design(fixture_design, tiny, relax="update") == ref_design_update(fixture_design, tiny)
        assert D.load_design(fixture_design, tiny, relax="merge", mark_tiny=True) == \
            ref_design_merge_marked(fixture_design, tiny)


def test_relax_follows_the_test_variable(fixture_design, monkeypatch):
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    assert D.load_design(fixture_design)["n"] == 3
    monkeypatch.setenv("STUDYGATE_TEST", "0")
    assert D.load_design(fixture_design)["n"] == 100


def test_missing_tiny_block(tmp_path):
    p = tmp_path / "d.json"
    p.write_text('{"n": 1}')
    assert D.load_design(str(p), True, relax="replace") == {"n": 1, "tiny_applied": True}
    for relax in ("merge", "update"):
        with pytest.raises(KeyError):
            D.load_design(str(p), True, relax=relax)


# --------------------------------------------------------------------------------------- config
@pytest.mark.parametrize("test_env", ["1", "0"])
def test_build_cfg_layers_modules_overrides_test_model_and_extra(monkeypatch, test_env):
    monkeypatch.setenv("STUDYGATE_TEST", test_env)
    test = test_env == "1"
    base = list(nm_config.load(HOST_CONFIG, test=test)["job.handler_modules"])
    cfg = build_cfg(["studygate.host.nm_extra_ops", "studygate.host.nm_more"],
                    {"job.idle_minutes": 7, "model.run": "model.study"}, {"job.poll_seconds": 3})
    assert list(cfg["job.handler_modules"]) == base + ["studygate.host.nm_extra_ops", "studygate.host.nm_more"]
    again_modules = build_cfg(list(cfg["job.handler_modules"]))
    assert list(again_modules["job.handler_modules"]) == list(cfg["job.handler_modules"])   # a module is added once
    assert cfg["job.idle_minutes"] == 7 and cfg["job.poll_seconds"] == 3
    assert cfg["model.run"] == ("model.tiny" if test else "model.study")                # test mode wins over overrides
    again = build_cfg(["studygate.host.nm_extra_ops", "studygate.host.nm_more"],
                      {"job.idle_minutes": 7, "model.run": "model.study"}, {"job.poll_seconds": 3})
    assert again.hash == cfg.hash
    assert build_cfg([], {"job.idle_minutes": 8}).hash != build_cfg([], {"job.idle_minutes": 7}).hash


def test_build_cfg_without_the_tiny_model_keeps_the_run_model(monkeypatch):
    monkeypatch.setenv("STUDYGATE_TEST", "1")
    assert build_cfg([], tiny_model=False)["model.run"] == "model.default"
    assert build_cfg([], test=False)["model.run"] == "model.default"        # an explicit test=False beats the variable


# --------------------------------------------------------------------------------------- JSON and atomic writes
def test_write_json_format_and_once(tmp_path):
    np = pytest.importorskip("numpy")
    p = str(tmp_path / "sub" / "a.json")
    io.write_json(p, {"b": np.int64(2), "a": np.array([1.5])})
    assert open(p).read() == '{\n "a": [\n  1.5\n ],\n "b": 2\n}\n'
    io.write_json(p, {"a": [1.5], "b": 2}, once=True)            # same bytes: fine
    with pytest.raises(RuntimeError):
        io.write_json(p, {"a": 1}, once=True)
    q = str(tmp_path / "b.json")
    io.write_json(q, {"x": 1}, trailing_newline=False, tmp_suffix=".tmp")
    assert open(q).read() == '{\n "x": 1\n}'
    assert sorted(os.listdir(tmp_path)) == ["b.json", "sub"]   # no temporary left behind


def _crash_on_replace(monkeypatch):
    def boom(src, dst):
        raise OSError("simulated crash before the rename")
    monkeypatch.setattr(io.os, "replace", boom)        # io.os is the os module: nm_orders sees the crash too


@pytest.mark.parametrize("writer", ["write_json", "nm_orders.atomic_write"])
def test_atomic_writes_survive_a_crash(tmp_path, monkeypatch, writer):
    p = str(tmp_path / "f.json")
    with open(p, "w") as f:
        f.write('{"old": true}')
    _crash_on_replace(monkeypatch)
    with pytest.raises(OSError):
        if writer == "write_json":
            io.write_json(p, {"new": True})
        else:
            nm_orders.atomic_write(p, '{"new": true}')    # the one atomic_write: host and local code share it
    assert open(p).read() == '{"old": true}'                   # the old file is whole


def test_write_json_bare_has_no_final_newline_and_the_same_bytes_as_the_reference(tmp_path):
    doc = {"b": [1, 2.5, None], "a": {"z": "\u00e9", "y": True}}
    old, new = str(tmp_path / "old" / "x.json"), str(tmp_path / "new" / "x.json")
    ref_write_json_bare(old, doc)
    assert io.write_json_bare(new, doc) == new
    assert open(new, "rb").read() == open(old, "rb").read() and not open(new).read().endswith("\n")
    assert os.listdir(os.path.dirname(new)) == ["x.json"]


def test_write_json_bad_value_leaves_file(tmp_path):
    p = str(tmp_path / "f.json")
    io.write_json(p, {"v": 1})
    with pytest.raises(TypeError):
        io.write_json(p, {"v": object()})
    assert io.read_json(p) == {"v": 1}


def test_read_json_missing(tmp_path):
    p = str(tmp_path / "none.json")
    with pytest.raises(FileNotFoundError):
        io.read_json(p)
    assert io.read_json(p, {}) == {}
    assert io.read_json(p, missing_ok=True) is None and io.read_json(p, [], missing_ok=True) == []


def test_hashes_and_slug(tmp_path):
    assert io.sha256_text("héllo") == hashlib.sha256("héllo".encode("utf-8")).hexdigest()
    p = tmp_path / "big"
    data = os.urandom((1 << 20) * 2 + 17)
    p.write_bytes(data)
    assert D.design_sha256(str(p)) == hashlib.sha256(data).hexdigest()
    assert io.slug("L3/N7:pos") == "L3_N7_pos"


# --------------------------------------------------------------------------------------- IDs and re-exports
def test_new_run_id_format():
    from studygate.host import nm_ids
    ref = nm_ids.parse_run(new_run_id("demo"))
    assert ref[0] == "demo" and len(ref[2]) == 4


def test_helpers_live_in_one_place():
    """No second copy of a host helper in studygate.common.io: the stdlib-only host modules hold these."""
    import pkgutil

    import studygate.common as FC
    assert "ids" not in {m.name for m in pkgutil.iter_modules(FC.__path__)}      # nm_ids.new_run_id is the one copy
    for n in ("atomic_write", "atomic_json", "sha256_file", "sha256_bytes"):
        assert not hasattr(io, n), f"studygate.common.io.{n} would be a second copy of a host helper"


# --------------------------------------------------------------------------------------- config readers
def _ref_with_value(cfg, key, value):
    out = copy.deepcopy(cfg)
    e = out.get(key)
    if isinstance(e, dict) and "status" in e:
        e["value"] = value
    else:
        out[key] = {"value": value, "status": "default", "source": "override"}
    return out


def _ref_val(cfg, key):
    e = cfg[key]
    return e["value"] if isinstance(e, dict) and "value" in e and "status" in e else e


def test_config_readers_match_the_reference(monkeypatch):
    from studygate.host import nm_config as N
    with open(HOST_CONFIG) as f:
        raw = json.load(f)
    over = {"job.idle_minutes": 5, "new.entry_x": [1, 2]}
    want = raw
    for k, v in over.items():
        want = _ref_with_value(want, k, v)
    for env in ("1", "0"):                          # load_doc never applies test values, under STUDYGATE_TEST or not
        monkeypatch.setenv("STUDYGATE_TEST", env)
        assert N.load_doc() == raw == N.load_doc(N.default_path())
        assert N.load_doc(overrides=over) == want
    cfg_obj = N.load(HOST_CONFIG, test=False)
    flat = {k: _ref_val(raw, k) for k in raw}
    for k in raw:
        assert N.val(raw, k) == _ref_val(raw, k) == N.val(cfg_obj, k) == N.val(flat, k)
    assert N.values(raw, sorted(raw)[:5]) == {k: _ref_val(raw, k) for k in sorted(raw)[:5]}
    with pytest.raises(KeyError):
        N.val({}, "missing.key")


def test_sha256_file_golden(tmp_path):
    """Pins the one file hash the kit shares (a golden value)."""
    from studygate.host import nm_orders
    p = tmp_path / "x.bin"
    p.write_bytes(b"hello\n" * 400000)  # spans several 1 MiB blocks
    assert nm_orders.sha256_file(str(p)) == "0a1d2e87635d06943de9aca54c61ca865d531478c8629c92fa5f56ccceef2a28"
