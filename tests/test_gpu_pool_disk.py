"""One local copy of each result, a disk guard and a ballast for the stop file.

The side fetcher wrote every finished unit into ``early/`` and the pool downloaded it again into ``results/``; nothing
deleted ``early/``, so hundreds of units once filled the disk and the controller could not write the host's stop file. These tests
run the pool on emulated hosts with a stand-in side fetcher.
"""
import errno
import json
import os
import threading
import time

import pytest

from interplab.exp import hf_sync as HS
from interplab.infra import gpu_pool as GP
from interplab.infra import gpu_pool_toy as TOY
from interplab.host import nm_orders
from interplab.infra import backends, gpu_session
from tests.test_gpu_pool import Rig, quiet, write_units  # noqa: F401  (Rig builds the pool on toy hosts)


class EarlySession(backends.LocalSession):
    """A local session with a Lambda-style ``early/`` and a thread that copies each finished result there, whole files
    only (as ``launch.fetch`` now does), and counts the result downloads the pool itself makes."""

    def __init__(self, host, info, early):
        super().__init__(host, info)
        self.early = early
        os.makedirs(early, exist_ok=True)
        self.downloads = []
        real = host.jget
        host.jget = lambda name, binary=False, _r=real: (self.downloads.append(name), _r(name, binary))[1]
        self.stop = threading.Event()
        self.peak = 0
        self.results_dir = getattr(type(self), "results_root", None)
        self.t = threading.Thread(target=self._fetch, daemon=True)
        self.t.start()

    def local_dirs(self):
        return [self.early]

    def _fetch(self):
        while not self.stop.is_set():
            try:
                for n in os.listdir(self.host.dir):
                    if "pool_toy" in n and n.endswith(".json") and not nm_orders.INDEX_RE.match(n) \
                            and not os.path.exists(os.path.join(self.early, n)):
                        data = open(os.path.join(self.host.dir, n), "rb").read()
                        nm_orders.atomic_write(os.path.join(self.early, n), data)
                self.peak = max(self.peak, self.bytes_now())
            except OSError:
                pass
            time.sleep(0.005)

    def bytes_now(self):
        tot = 0
        for d in (self.early, self.results_dir):
            for root, _, files in os.walk(d or self.early):
                tot += sum(os.path.getsize(os.path.join(root, f)) for f in files)
            if d is None:
                break
        return tot


class EarlyBackend(TOY.ToyBackend):
    sessions = []

    def open(self, run_id, max_minutes):
        s = super().open(run_id, max_minutes)
        es = EarlySession(s.host, s.info, os.path.join(self.root, run_id, "early"))
        self.sessions.append(es)
        return es

    def close(self, session, timeout=30):
        session.stop.set()
        session.t.join(2)
        return super().close(session, timeout)


def early_rig(tmp_path, n=20, **over):
    EarlyBackend.sessions = []
    rig = Rig(tmp_path, [0.0], n=n, **over)
    root = os.path.join(rig.work, "sessions")

    def factory(wid):
        b = EarlyBackend(rig.cfg, root, rig.gate, hourly_usd=2.0, max_minutes=30)
        rig.backends.append(b)
        return b
    rig.pool.backend_factory = factory
    EarlySession.results_root = os.path.join(rig.work, "results")
    return rig


def size_of(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def test_the_pool_takes_the_early_copy_and_leaves_one(tmp_path):
    rig = early_rig(tmp_path)
    summary = rig.run()
    results = os.path.join(rig.work, "results")
    unit_bytes = size_of(results)
    assert unit_bytes > 0
    es = EarlyBackend.sessions[0]
    # every early file is an empty tombstone: no second copy stays on disk
    nonempty = [n for n in os.listdir(es.early) if os.path.getsize(os.path.join(es.early, n)) > 0
                and "index" not in n]
    assert nonempty == []
    # peak local bytes (early + results) stayed at about one copy: never twice what the units hold
    assert es.peak <= unit_bytes * 1.2, (es.peak, unit_bytes)
    # a unit the fetcher had not copied yet is downloaded once; the rest come from early/ with no download
    fetched = [n for n in es.downloads if "pool_toy" in n and "index" not in n]
    assert len(fetched) < 20
    # the results are the host's bytes
    for uid_dir in os.listdir(results):
        for n in os.listdir(os.path.join(results, uid_dir)):
            assert os.path.getsize(os.path.join(results, uid_dir, n)) > 0


def test_a_pool_that_polls_slowly_downloads_no_result_at_all(tmp_path):
    rig = early_rig(tmp_path, n=6, tick_s=0.3)
    rig.run()
    es = EarlyBackend.sessions[0]
    assert [n for n in es.downloads if "pool_toy" in n and "index" not in n] == []
    assert size_of(os.path.join(rig.work, "results")) > 0
    assert all(os.path.getsize(os.path.join(es.early, n)) == 0 for n in os.listdir(es.early)
               if "pool_toy" in n and "index" not in n)


def test_take_early_moves_and_leaves_a_tombstone(tmp_path):
    ed, dest = tmp_path / "early", tmp_path / "res" / "u1" / "a.npz"
    ed.mkdir()
    (ed / "nm_x.npz").write_bytes(b"abc" * 100)
    got = GP.take_early(str(ed), "nm_x.npz", str(dest))
    assert got["bytes"] == 300 and got["sha256"] == nm_orders.sha256_bytes(b"abc" * 100)
    assert dest.read_bytes() == b"abc" * 100
    assert (ed / "nm_x.npz").stat().st_size == 0          # the name stays known to a restarted fetcher
    assert GP.take_early(str(ed), "nm_x.npz", str(dest)) is None   # a tombstone is no copy
    assert GP.take_early(str(ed), "missing.npz", str(dest)) is None
    assert GP.take_early(None, "nm_x.npz", str(dest)) is None


def _manifest(raw, rel, data):
    os.makedirs(raw, exist_ok=True)
    m = dict(files={rel: dict(sha256=nm_orders.sha256_bytes(data), size=len(data), verified=True, evicted=True)})
    with open(os.path.join(raw, HS.MANIFEST), "w") as fh:
        json.dump(m, fh)


class FakeT:
    def __init__(self):
        self.gets = []

    def jlist(self):
        return []

    def jget(self, name, binary=False):
        self.gets.append(name)
        return b"x"


def test_an_index_for_an_evicted_verified_file_downloads_nothing(tmp_path):
    raw = str(tmp_path / "raw")
    data = b"z" * 1000
    rel = "results/u1/part.npz"
    _manifest(raw, rel, data)
    t = FakeT()
    hs = GP.PoolHandshake(t, str(tmp_path / "hs"), 16)
    hs.raw_root = raw
    dst = os.path.join(raw, rel)
    hs.dest["nm_r.npz"] = dst
    r = dict(name="nm_r.npz", bytes=len(data), sha256=nm_orders.sha256_bytes(data))
    assert hs._fetch_verified(r, str(tmp_path / "early")) == dst
    assert t.gets == [] and not os.path.exists(dst)
    # a manifest entry with another sha256 does not vouch: the file is fetched (and fails its check here)
    bad = dict(r, sha256="0" * 64)
    with pytest.raises(RuntimeError):
        hs._fetch_verified(bad, str(tmp_path / "early"))
    assert t.gets


def test_ensure_free_evicts_then_waits_then_raises(tmp_path):
    raw = str(tmp_path)
    data = b"q" * 5000
    rel = "results/u1/p.npz"
    os.makedirs(os.path.join(raw, "results", "u1"))
    open(os.path.join(raw, rel), "wb").write(data)
    _manifest(raw, rel, data)
    freed = {"v": 1e9}

    def free():
        return freed["v"] if os.path.exists(os.path.join(raw, rel)) else 5e9
    assert HS.ensure_free(raw, 2.0, free=free, log=quiet) >= 2e9      # eviction freed the disk
    assert not os.path.exists(os.path.join(raw, rel))
    t = [0.0]
    with pytest.raises(HS.DiskLow):
        HS.ensure_free(raw, 2.0, wait_s=30, free=lambda: 1e9, log=quiet, sleep=lambda s: t.__setitem__(0, t[0] + s),
                       now=lambda: t[0])
    assert HS.ensure_free(raw, 2.0, free=lambda: 9e9, log=quiet) == 9e9   # plenty free: nothing happens


def test_the_stop_file_is_written_on_a_full_disk_by_freeing_the_ballast(tmp_path):
    t = FakeT()
    sent = []
    t.jput = lambda name, data: sent.append(name)
    hs = gpu_session.Handshake(t, str(tmp_path / "hs"), 16)
    assert hs.make_ballast(1) and os.path.getsize(os.path.join(hs.dir, hs.BALLAST)) == 2 ** 20
    real, calls = hs._save, []

    def full():
        calls.append(1)
        if os.path.exists(os.path.join(hs.dir, hs.BALLAST)):
            raise OSError(errno.ENOSPC, "No space left on device")
        real()
    hs._save = full
    hs.send_stop()
    assert any(n.startswith("nm_stop") or "stop" in n for n in sent)
    assert not os.path.exists(os.path.join(hs.dir, hs.BALLAST))
    # another error is not swallowed
    hs2 = gpu_session.Handshake(t, str(tmp_path / "hs2"), 16)
    hs2._save = lambda: (_ for _ in ()).throw(OSError(errno.EIO, "io"))
    with pytest.raises(OSError):
        hs2.send_stop()


def test_take_early_keeps_the_bytes_when_the_index_check_hard_linked_the_copy(tmp_path):
    ed, dest = tmp_path / "early", tmp_path / "res" / "a.npz"
    ed.mkdir()
    dest.parent.mkdir()
    (ed / "nm_x.npz").write_bytes(b"k" * 50)
    os.link(ed / "nm_x.npz", dest)                     # what Handshake._fetch_verified_body does
    got = GP.take_early(str(ed), "nm_x.npz", str(dest))
    assert got["bytes"] == 50 and dest.read_bytes() == b"k" * 50
    assert (ed / "nm_x.npz").stat().st_size == 0
    os.link(dest, ed / "again.npz")
    GP.drop_early(str(ed), "again.npz")                # the final sweep must not empty the result
    assert dest.read_bytes() == b"k" * 50 and (ed / "again.npz").stat().st_size == 0


# ---------------------------------------------------------------- review fixes
def test_the_final_retrieval_skips_taken_results_and_stops_on_low_disk(tmp_path):
    from interplab.infra import lambda_session as ls
    early, out = tmp_path / "early", tmp_path / "out"
    early.mkdir()
    out.mkdir()
    (early / "nm_a.npz").write_bytes(b"")                 # taken by the pool
    (early / "nm_b.npz").write_bytes(b"data")             # a real early copy: not a marker
    asked = []

    def fake_get(j, n, binary=False):
        asked.append(n)
        return b"host-" + n.encode()
    got = ls.retrieve_final("j", ["nm_a.npz", "nm_b.npz", "nm_c.npz"], str(out), str(early), log=quiet, jget_fn=fake_get)
    assert got == ["nm_b.npz", "nm_c.npz"] and "nm_a.npz" not in asked
    assert sorted(os.listdir(out)) == ["nm_b.npz", "nm_c.npz"]            # no .tmp left behind
    asked.clear()
    assert ls.retrieve_final("j", ["nm_d.npz"], str(out), str(early), log=quiet, jget_fn=fake_get, min_free_gb=1e9) == []
    assert asked == []                                                      # disk guard: nothing is written


def test_drop_early_leaves_a_marker_even_when_the_fetcher_has_not_written_yet(tmp_path):
    from interplab.infra import lambda_session as ls
    ed = tmp_path / "early"
    ed.mkdir()
    GP.drop_early(str(ed), "nm_late.npz")
    assert ls.is_taken(str(ed), "nm_late.npz")
    GP.drop_early(str(tmp_path / "no_such_dir"), "x")       # no early dir (local session): nothing happens


def test_take_early_leaves_a_copy_that_differs_from_the_index(tmp_path):
    ed, dest = tmp_path / "early", tmp_path / "res" / "a.npz"
    ed.mkdir()
    (ed / "nm_x.npz").write_bytes(b"half-written")
    good = (len(b"half-written"), nm_orders.sha256_bytes(b"half-written"))
    assert GP.take_early(str(ed), "nm_x.npz", str(dest), (good[0] + 1, good[1])) is None      # wrong size
    assert GP.take_early(str(ed), "nm_x.npz", str(dest), (good[0], "0" * 64)) is None          # wrong sha256
    assert (ed / "nm_x.npz").read_bytes() == b"half-written" and not dest.exists()
    assert GP.take_early(str(ed), "nm_x.npz", str(dest), good)["bytes"] == good[0]


def test_disk_low_is_not_retried_as_a_network_error(tmp_path):
    rig = Rig(tmp_path, [0.0], n=1)
    w = GP.Worker.__new__(GP.Worker)
    w.pool, w.say = rig.pool, quiet
    calls = []

    def low():
        calls.append(1)
        raise HS.DiskLow("full")
    with pytest.raises(HS.DiskLow):
        w.net(low)
    assert len(calls) == 1
    flaky = []

    def once():
        flaky.append(1)
        if len(flaky) == 1:
            raise ConnectionError("blip")
        return "ok"
    assert w.net(once) == "ok" and len(flaky) == 2          # other errors still retry


def test_the_pool_work_dir_is_the_hf_sync_raw_root(tmp_path):
    """A real HfSync upload and eviction under the pool's work dir is what ``accepted_without_file`` reads."""
    rig = Rig(tmp_path, [0.0], n=1)
    raw = rig.work
    dest = rig.pool.result_file("u001", "part.npz")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = b"npz-bytes" * 100
    with open(dest, "wb") as fh:
        fh.write(data)

    class FakeIO:
        def upload(self, pairs, message):
            return "c1"

        def list(self, prefix):
            return {f"{prefix.rsplit('/results', 1)[0]}/results/u001/part.npz": len(data)}

        def download(self, path, dest):
            raise AssertionError("no download expected")
    sync = HS.HfSync(raw, "studies/t", evict=True, io=FakeIO(), log=quiet)
    assert sync._sync(["u001"]) is True
    assert not os.path.exists(dest)                                     # evicted
    hs = GP.PoolHandshake(FakeT(), str(tmp_path / "hs"), 16)
    hs.raw_root = rig.pool.work                                          # what Worker._open sets
    r = dict(name="nm_r.npz", bytes=len(data), sha256=nm_orders.sha256_bytes(data))
    assert hs.accepted_without_file(dest, r)
    assert not hs.accepted_without_file(dest, dict(r, bytes=len(data) + 1))


def test_the_final_sweep_keeps_an_early_copy_when_the_result_copy_differs(tmp_path):
    ed = tmp_path / "early"
    ed.mkdir()
    (ed / "nm_x.npz").write_bytes(b"early-copy")
    dst = tmp_path / "results" / "u1" / "x.npz"
    dst.parent.mkdir(parents=True)
    dst.write_bytes(b"other-byte")                                      # same size, other content
    hs = GP.PoolHandshake(FakeT(), str(tmp_path / "hs"), 16)
    hs.dest["nm_x.npz"] = str(dst)
    hs.indexed["1"] = dict(results=[dict(name="nm_x.npz", bytes=10, sha256=nm_orders.sha256_bytes(b"early-copy"))])
    w = GP.Worker.__new__(GP.Worker)
    w.hs, w.say = hs, quiet
    w.session = type("S", (), {"local_dirs": lambda self: [str(ed)]})()
    w._sweep_early_final()
    assert (ed / "nm_x.npz").read_bytes() == b"early-copy"             # not emptied: our copy does not match the index
    dst.write_bytes(b"early-copy")
    w._sweep_early_final()
    assert (ed / "nm_x.npz").stat().st_size == 0


def test_disk_low_in_a_running_order_keeps_the_claim_and_the_host(tmp_path, monkeypatch):
    """With the keep-the-batch path: a DiskLow while fetching keeps the units claimed and the host open."""
    def low(*a, **kw):
        raise HS.DiskLow("free disk stayed under the guard")
    monkeypatch.setattr(HS, "ensure_free", low)
    rig = Rig(tmp_path, [0.0], n=4)
    rig.run()
    w = next(iter(rig.pool.workers.values())) if isinstance(rig.pool.workers, dict) else rig.pool.workers[0]
    assert w.keep_batch is True
    c = rig.pool.queue.counts()
    assert c["done"] == 0 and c.get("claimed", 0) > 0              # nothing released, nothing lost
    assert rig.backends[0].closed == []                              # the host was not closed
    for h in rig.my_hosts():                                         # it stays open by design: stop it before the folder goes
        h.kill()


def test_the_free_disk_guard_has_one_default_of_one_gb(monkeypatch):
    monkeypatch.delenv("INTERPLAB_MIN_FREE_GB", raising=False)
    assert HS.FETCH_FREE_GB == 1.0 and HS.fetch_free_gb() == 1.0
    monkeypatch.setenv("INTERPLAB_MIN_FREE_GB", "3.5")
    assert HS.fetch_free_gb() == 3.5
    # ensure_free reads it: 2 GB free passes under the 1 GB default, waits under a 3.5 GB override
    monkeypatch.delenv("INTERPLAB_MIN_FREE_GB")
    assert HS.ensure_free("/nonexistent-root", free=lambda: 2e9, log=quiet) == 2e9
