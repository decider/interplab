"""Contract tests for the work-order and result formats and the host config. Stdlib only."""
import fnmatch
import json
import os

import pytest

from studygate.host import nm_config, nm_orders

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "studygate", "config", "host_config.json")
KINDS = ["echo", "generate", "agent_episode", "api_agent_episode", "record", "ablate", "steer", "score_text",
         "pool_toy", "my_op", "op2", "x"]


def test_orders_round_trip_and_end_marker():
    orders = nm_orders.make_orders(7, [("echo", {"case_id": "c000001"}), ("record", {"x": [1, 2]})], "abc")
    assert [o["order_id"] for o in orders] == ["0007-1", "0007-2"]
    text = nm_orders.orders_text(7, orders)
    assert json.loads(text.splitlines()[-1]) == {"end": True, "n": 2}
    assert nm_orders.parse_orders(text, 7) == orders
    # incomplete until the end line is there and counts every order
    assert nm_orders.parse_orders("\n".join(text.splitlines()[:-1]), 7) is None
    assert nm_orders.parse_orders(text.replace('"n": 2', '"n": 3'), 7) is None
    assert nm_orders.parse_orders(text[: len(text) // 2], 7) is None   # torn mid-line
    with pytest.raises(nm_orders.OrderFormatError):   # complete but numbered for another file
        nm_orders.parse_orders(text, 8)


def test_result_names_parse_and_match_fetch_patterns():
    """Every result, index and checkpoint name matches the launch's --fetch patterns (fnmatch, as
    lambda_session.py and launch.py fetch use it)."""
    cfg = nm_config.load(CONFIG, test=False)
    assert tuple(cfg["host.fetch_patterns"]) == nm_orders.FETCH_PATTERNS
    pats = nm_orders.launch_fetch(cfg["host.fetch_patterns"])   # what the launch builders pass as --fetch
    assert tuple(pats) == nm_orders.FETCH and "nm_*" not in pats
    names = []
    for kind in KINDS:
        for oid in ("0001-1", "0042-17", "9999-200"):
            for part in (None, "graph", "faith", "p00", "layer-3"):
                for ext in nm_orders.RESULT_EXTS:
                    n = nm_orders.result_name(kind, oid, part, ext)
                    assert nm_orders.parse_result_name(n) == dict(kind=kind, order_id=oid, part=part, ext=ext)
                    names.append(n)
    names += [nm_orders.index_name(n) for n in (1, 12, 9999)]
    names += [nm_orders.ckpt_name(k, p, "json" if p == "index" else "npz") for k in (0, 7, 123) for p in ("00", "17", "index")]
    for n in names:   # the side fetcher's test, and the end-of-run retrieval's (lambda_session.py launch)
        assert any(fnmatch.fnmatch(n, p) for p in pats), n
        assert nm_orders.is_fetched(n, pats)
    # files that must not be fetched as results: sandbox signals and uploads, temporaries, host bookkeeping
    for n in ("orders_0001.jsonl", "stop_0001.txt", "deadline_0002.json", "up_ckpt.p00", "up_ckpt.json",
              "nm_echo_0001-1.json.tmp.123", ".nm_progress_0001.jsonl", "status.json", "ckpt_3_000.npz"):
        assert not nm_orders.is_fetched(n, pats), n
    host = sorted(f for f in os.listdir(os.path.join(ROOT, "studygate", "host")) if f.startswith("nm_"))
    assert host and not any(nm_orders.is_fetched(f, pats) for f in host)   # the host's own code is never fetched
    with pytest.raises(ValueError):   # a result outside RESULT_EXTS could not be written (nor fetched)
        nm_orders.result_name("echo", "0001-1", None, "txt")
    assert nm_orders.parse_result_name("nm_echo_0001-1.txt") is None


@pytest.mark.parametrize("bad", [("Echo", "0001-1"), ("echo", "1-1"), ("echo", "0001-0"), ("echo_", "0001-1")])
def test_bad_result_names_are_refused(bad):
    with pytest.raises(ValueError):
        nm_orders.result_name(*bad)
    with pytest.raises(ValueError):
        nm_orders.result_name("echo", "0001-1", part="a_b")   # '_' would make the part ambiguous


def test_index_checks_sha_size_and_limit(tmp_path):
    data = b"hello"
    (tmp_path / "nm_echo_0001-1.json").write_bytes(data)
    good = dict(name="nm_echo_0001-1.json", order_id="0001-1", kind="echo",
                sha256=nm_orders.sha256_bytes(data), bytes=len(data))
    doc = nm_orders.make_index(1, [dict(order_id="0001-1", kind="echo", status="done", seconds=1.0, restarts=0,
                                        results=[good["name"]])], [good], "h", "gpu_run-x", "m@1")
    assert nm_orders.check_index(doc, 1) == []
    assert nm_orders.verify_results(doc, str(tmp_path)) == {good["name"]: True}
    (tmp_path / "nm_echo_0001-1.json").write_bytes(b"hellO")
    assert nm_orders.verify_results(doc, str(tmp_path)) == {good["name"]: False}
    over = dict(good, bytes=nm_orders.MAX_RESULT_BYTES + 1)
    assert any("above" in p for p in nm_orders.check_index(dict(doc, results=[over]), 1))
    assert nm_orders.MAX_RESULT_BYTES == 64 * 2 ** 20


def test_binary_upload_protocol(tmp_path):
    data = os.urandom(1000)
    files = nm_orders.upload_files("ckpt_3.npz", data, chunk_bytes=300)
    assert [n for n, _ in files] == ["up_ckpt_3.npz.p00", "up_ckpt_3.npz.p01", "up_ckpt_3.npz.p02",
                                     "up_ckpt_3.npz.p03", "up_ckpt_3.npz.json"]   # the manifest last
    for n, b in files[:-1]:   # parts only: not complete yet
        (tmp_path / n).write_bytes(b)
    assert nm_orders.read_upload(str(tmp_path), "ckpt_3.npz") is None
    (tmp_path / files[-1][0]).write_bytes(files[-1][1])
    assert nm_orders.read_upload(str(tmp_path), "ckpt_3.npz") == data
    (tmp_path / files[1][0]).write_bytes(b"x" * 300)   # a corrupt part is never accepted
    assert nm_orders.read_upload(str(tmp_path), "ckpt_3.npz") is None


# ------------------------------------------------------------------------------------------------------ config
def test_every_config_entry_has_value_status_source():
    """Every config entry has exactly value, status and source, and the file passes the config check."""
    doc = json.load(open(CONFIG))
    assert nm_config.check(doc) == []
    for name, e in doc.items():
        assert set(e) == {"value", "status", "source"}, name
        assert e["status"] in nm_config.STATUSES, name
        assert e["source"].strip(), name
        assert nm_config.NAME_RE.match(name), name


def test_config_hash_tracks_values_only():
    a = nm_config.load(CONFIG, test=False)
    doc = json.load(open(CONFIG))
    doc["job.poll_seconds"]["status"] = "frozen"   # freezing without a change keeps the hash
    doc["job.poll_seconds"]["source"] += " (frozen after a pilot)"
    assert nm_config.Config(doc).hash == a.hash
    doc["job.poll_seconds"]["value"] = 11
    assert nm_config.Config(doc).hash != a.hash
    t = nm_config.load(CONFIG, test=True)
    assert t.hash != a.hash and t["job.poll_seconds"] != a["job.poll_seconds"]
    # the effective document the sandbox writes into the job dir gives the host the same hash
    eff = nm_config.Config(t.to_doc(), test=False)
    assert eff.hash == t.hash and eff.values == t.values
    assert set(t.to_doc()) == set(doc) and all(set(e) == {"value", "status", "source"} for e in t.to_doc().values())


def test_config_refuses_unknown_names_bad_pins_and_duplicates(tmp_path):
    c = nm_config.load(CONFIG, test=False)
    with pytest.raises(KeyError):
        c["job.poll_secondz"]
    with pytest.raises(KeyError):
        nm_config.load(CONFIG, overrides={"no.such": 1})
    with pytest.raises(ValueError):   # model.run must name a pinned model entry
        nm_config.load(CONFIG, overrides={"model.run": "model.dtype"})
    with pytest.raises(ValueError):
        nm_config.load(CONFIG, overrides={"model.tiny": {"repo": "x/y", "revision": "main"}})
    pin = c.model_pin()
    assert pin["key"] == "qwen3-4b@1cfa9a7" and pin["shape"] == {"layers": 36, "neurons": 9728}
    assert nm_config.model_key("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c") == "qwen3-4b@1cfa9a7"
    tiny = nm_config.load(CONFIG, test=True, overrides={"model.run": "model.tiny"}).model_pin()
    assert tiny["key"] == "tiny-qwen3forcausallm@25bb9b8" and tiny["shape"] == {"layers": 2, "neurons": 32}
    p = tmp_path / "dup.json"
    p.write_text('{"a.b": {"value": 1, "status": "default", "source": "default"}, '
                 '"a.b": {"value": 2, "status": "default", "source": "default"}}')
    with pytest.raises(ValueError, match="duplicate"):
        nm_config.load(str(p))
    p.write_text('{"a.b": {"value": 1, "status": "default", "source": "default", "note": "x"}}')
    with pytest.raises(ValueError, match="exactly value, status and source"):
        nm_config.load(str(p))


def test_raw_document_reader_hashes_like_the_loader():
    """`load_doc` (the raw reader local code uses) gives a document whose Config hash is the loader's hash."""
    doc = nm_config.load_doc()
    assert nm_config.Config(doc).hash == nm_config.load(CONFIG, test=False).hash
    assert nm_config.default_path() == CONFIG
