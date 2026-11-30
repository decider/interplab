"""Records: one folder per study in git, one raw store per study outside git, and an offline loader for both.

    data = Study.load("my_study")        # any script or notebook; no lifecycle, no network
    data.units()                         # every unit sent, joined with its result (status, op, arm, outputs)
    data.transcripts()                   # agent and generate outputs, thinking included
    data.captures("w000_u0003")          # the unit's arrays (an npz as a dict of numpy arrays)
    data.scores("judge")                 # {unit_id: value} for one evaluator

Record folder (git, small): ``studies/<id>/`` holds study.json, study.py, smoke_receipt.json,
lock.json, receipts/ (cost lines), results/analysis.json (the confirmatory result), explore/ (exploratory outputs,
kept apart), RESULTS.md and raw.json (where the raw store lives on HF).

Raw store (``runs/exp/<id>/``, ignored by git, uploaded to the private HF dataset): waves/wave_NNN.jsonl (each wave's
units, written and hashed before they are sent), results/<unit_id>/<part>.json|.npz, scores/<evaluator>.jsonl,
progress.json, status.json, events.jsonl, and hf_sync.json (what ``run --hf-sync`` uploaded; a captured npz that
``--hf-evict`` deleted is fetched back from HF by ``RawStore.capture``).
"""
from __future__ import annotations

import glob
import json
import os

from studygate.common import io as cio

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STUDIES = os.environ.get("STUDYGATE_STUDIES") or os.path.join(REPO, "studies")
FORMAT_VERSION = 1      # saved record files carry it; readers accept files without it (older than this field)
RAW_ROOT = os.path.join(REPO, "runs", "exp")


def part_for(uid):
    from studygate.infra.gpu_pool import part_for as pf
    return pf(uid)


def study_folder(id_or_path):
    """The record folder of a study: a folder path, a study.json path, or an id under studies."""
    p = str(id_or_path)
    if p.endswith(".json"):
        return os.path.dirname(os.path.abspath(p))
    if os.path.isdir(p):
        return os.path.abspath(p)
    return os.path.join(STUDIES, p)


class Record:
    """The study's record folder (in git)."""

    def __init__(self, folder):
        self.folder = os.path.abspath(folder)

    def path(self, *parts):
        return os.path.join(self.folder, *parts)

    @property
    def spec_path(self):
        return self.path("study.json")

    def smoke_receipt(self):
        return cio.read_json(self.path("smoke_receipt.json"), default=None, missing_ok=True)

    def write_smoke_receipt(self, d):
        cio.write_json(self.path("smoke_receipt.json"), dict(d, format_version=FORMAT_VERSION))

    def lock(self):
        return cio.read_json(self.path("lock.json"), default=None, missing_ok=True)

    def write_lock(self, d):
        cio.write_json(self.path("lock.json"), dict(d, format_version=FORMAT_VERSION))

    def analysis(self):
        return cio.read_json(self.path("results", "analysis.json"), default=None, missing_ok=True)

    def write_analysis(self, d):
        os.makedirs(self.path("results"), exist_ok=True)
        cio.write_json(self.path("results", "analysis.json"), d)

    def write_explore(self, name, d):
        os.makedirs(self.path("explore"), exist_ok=True)
        cio.write_json(self.path("explore", f"{cio.slug(name)}.json"), dict(d, label="exploratory"))
        return self.path("explore", f"{cio.slug(name)}.json")

    def add_receipt(self, row):
        os.makedirs(self.path("receipts"), exist_ok=True)
        with open(self.path("receipts", "costs.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(row, format_version=FORMAT_VERSION), sort_keys=True) + "\n")

    def receipts(self):
        return cio.read_jsonl(self.path("receipts", "costs.jsonl")) if os.path.exists(
            self.path("receipts", "costs.jsonl")) else []


class RawStore:
    """The raw outputs of one study (outside git)."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self._auto_budget = None
        self._cache = {}     # path -> (size, mtime_ns, parsed): a file is re-read only when it changed

    def _cached(self, path, load, default=None):
        """``load(path)`` memoised on the file's size and mtime, so a repeated read of an unchanged file is one stat.
        Another process (the pool, a resumed run) that rewrites a file is seen at once."""
        try:
            st = os.stat(path)
        except FileNotFoundError:
            self._cache.pop(path, None)
            return default
        key = (st.st_size, st.st_mtime_ns)
        hit = self._cache.get(path)
        if hit and hit[0] == key:
            return hit[1]
        val = load(path)
        self._cache[path] = (key, val)
        return val

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    # waves
    def wave_paths(self):
        return sorted(glob.glob(self.path("waves", "wave_*.jsonl")))

    def write_wave(self, k, units):
        """Write wave ``k``'s units (sorted keys, one per line) and return the file's sha256. Done before sending."""
        os.makedirs(self.path("waves"), exist_ok=True)
        p = self.path("waves", f"wave_{k:03d}.jsonl")
        text = "".join(json.dumps(u, sort_keys=True) + "\n" for u in units)
        from studygate.host import nm_orders
        nm_orders.atomic_write(p, text.encode())
        return cio.sha256_text(text)

    def waves(self):
        return [list(self._cached(p, cio.read_jsonl, [])) for p in self.wave_paths()]

    # results
    def result_dir(self, uid):
        return self.path("results", uid)

    def result(self, uid):
        p = os.path.join(self.result_dir(uid), part_for(uid) + ".json")
        return self._cached(p, lambda q: cio.read_json(q, default=None, missing_ok=True))

    def write_result(self, uid, res, arrays=None):
        d = self.result_dir(uid)
        os.makedirs(d, exist_ok=True)
        if arrays:
            import numpy as np
            np.savez(os.path.join(d, part_for(uid) + ".npz"), **arrays)
        cio.write_json(os.path.join(d, part_for(uid) + ".json"), res)

    hf_io = None      # tests: an object with ``download`` in place of the real HF call (hf_sync.HfStoreIO)

    capture_mb = None   # the read cache bound in MB for evicted files (None: $STUDYGATE_EXP_CAPTURE_MB, else 512)
    log = staticmethod(print)

    def capture(self, uid, budget_mb=None):
        """One unit's arrays. A local npz is read as is (no network). A file ``--hf-evict`` deleted is fetched into the
        bounded cache (``hf_sync.fetch_cached``, sha256 checked), read, and dropped once the cache is over its bound, so
        a loop over every capture never refills the disk."""
        rel = f"results/{uid}/{part_for(uid)}.npz"
        p = os.path.join(self.root, rel)
        cached = False
        if not os.path.exists(p):
            from studygate.exp import hf_sync
            budget = self.read_budget_mb() if budget_mb is None else budget_mb
            p = hf_sync.fetch_cached(self.root, rel, self.hf_io, budget)
            if p is None:
                return None
            cached = True
        import numpy as np
        try:
            with np.load(p) as z:
                return {k: z[k] for k in z.files}
        finally:
            if cached:
                hf_sync.release_cached(self.root, p, budget)

    def read_budget_mb(self, uids=None):
        """The cache bound for a read of every capture (``uids``): the configured bound, or 0 when the disk guard fires."""
        from studygate.exp import hf_sync
        if uids is None:                     # a loop of single ``capture`` calls: decide once per store, log once
            if self._auto_budget is None:
                self._auto_budget = hf_sync.read_budget_mb(self.root, None, self.log, budget_mb=self.capture_mb)
            return self._auto_budget
        return hf_sync.read_budget_mb(self.root, uids, self.log, budget_mb=self.capture_mb)

    # scores
    def add_scores(self, name, rows):
        os.makedirs(self.path("scores"), exist_ok=True)
        with open(self.path("scores", f"{name}.jsonl"), "a") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")

    def scores(self, name):
        p = self.path("scores", f"{name}.jsonl")
        out = {}
        for r in (cio.read_jsonl(p) if os.path.exists(p) else []):
            out[r["unit_id"]] = r     # the last line for a unit wins (a re-grade replaces)
        return out


class StudyData:
    """Read-only view of one study's spec, record and raw outputs. Every method works offline from local files."""

    def __init__(self, record: Record, raw: RawStore, spec=None):
        self.record, self.raw, self._spec = record, raw, spec

    @property
    def spec(self):
        if self._spec is None and os.path.exists(self.record.spec_path):
            from studygate.exp.spec import load_spec
            self._spec = load_spec(self.record.spec_path)
        return self._spec

    def sent(self):
        """Every unit sent, in wave order (each with its ``wave``)."""
        out = []
        for k, wave in enumerate(self.raw.waves()):
            out += [dict(u, wave=k) for u in wave]
        return out

    def units(self, op=None, arm=None, status=None):
        """Sent units joined with their results (``result`` is None while a unit is pending)."""
        out = []
        for u in self.sent():
            r = self.raw.result(u["unit_id"])
            row = dict(u, result=r, status=(r or {}).get("status", "pending"))
            if (op is None or u.get("op") == op) and (arm is None or u.get("arm") == arm) and \
                    (status is None or row["status"] == status):
                out.append(row)
        return out

    def done(self):
        return [u for u in self.units() if u["result"] is not None]

    def results(self):
        return {u["unit_id"]: u["result"] for u in self.done()}

    def transcripts(self):
        """Agent episodes and generated samples, one dict per unit: unit_id, arm, op and the full output."""
        out = []
        for u in self.done():
            r = u["result"]
            if "episode" in r:
                out.append(dict(unit_id=u["unit_id"], arm=u.get("arm"), op=u["op"], episode=r["episode"]))
            elif "samples" in r:
                out.append(dict(unit_id=u["unit_id"], arm=u.get("arm"), op=u["op"], samples=r["samples"]))
        return out

    def captures(self, uid=None):
        """One unit's arrays, or {unit_id: arrays} for every unit that kept some."""
        if uid is not None:
            return self.raw.capture(uid)
        uids = [u["unit_id"] for u in self.done()]
        budget = self.raw.read_budget_mb(uids)          # disk guard: a low disk means every fetched file is dropped at once
        return {u: c for u in uids if (c := self.raw.capture(u, budget)) is not None}

    def scores(self, name):
        return {k: v.get("value") for k, v in self.raw.scores(name).items()}

    def score_rows(self, name):
        return self.raw.scores(name)

    def analysis(self):
        return self.record.analysis()


def raw_root_for(folder, sid):
    """The raw store root: raw.json's ``local`` if set, else $STUDYGATE_EXP_RAW/<id>, else runs/exp/<id>."""
    meta = cio.read_json(os.path.join(folder, "raw.json"), default=None, missing_ok=True) or {}
    if meta.get("local"):
        p = meta["local"]
        return p if os.path.isabs(p) else os.path.join(REPO, p)
    return os.path.join(os.environ.get("STUDYGATE_EXP_RAW") or RAW_ROOT, sid)


class Study:
    @staticmethod
    def load(id_or_path, raw=None) -> StudyData:
        folder = study_folder(id_or_path)
        sid = os.path.basename(folder.rstrip("/"))
        doc = cio.read_json(os.path.join(folder, "study.json"), default=None, missing_ok=True)
        if doc and doc.get("id"):
            sid = doc["id"]
        return StudyData(Record(folder), RawStore(raw or raw_root_for(folder, sid)))
