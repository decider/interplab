"""Save, list and restore portable study snapshots in your private Hugging Face dataset."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from interplab.exp import hf_sync
from interplab.exp.records import Study
from interplab.host.nm_orders import sha256_file
from interplab.infra import hf_store

ROOT = "interplab-history/v1"
INDEX = "snapshot.json"
SCHEMA = "interplab.study-snapshot.v1"
NAME = r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}"
PATHS = (
    "study/study.json", "study/lock.json", "study/smoke_receipt.json", "study/RESULTS.md",
    "study/results/analysis.json", "study/receipts/costs.jsonl",
    "raw/waves/wave_*.jsonl", "raw/results/*/*.json", "raw/results/*/*.npz", "raw/scores/*.jsonl",
)
PATH_RE = re.compile(
    r"(?:study/(?:study\.json|lock\.json|smoke_receipt\.json|RESULTS\.md|results/analysis\.json|receipts/costs\.jsonl)"
    rf"|raw/(?:waves/wave_[0-9]+\.jsonl|results/{NAME}/{NAME}\.(?:json|npz)|scores/{NAME}\.jsonl))"
)


def _prefix(name):
    if not re.fullmatch(NAME, name):
        raise ValueError("snapshot name must be 1–128 letters, digits, dashes, underscores or dots, with no leading dot")
    return f"{ROOT}/{name}"


def _private_head():
    info = hf_store.api().repo_info(hf_store.repo_id(), repo_type="dataset")
    if info.private is not True:
        raise PermissionError("run history requires a private Hugging Face dataset")
    if not info.sha:
        raise ValueError("could not resolve the dataset revision")
    return info.sha


def _entries(prefix, revision):
    from huggingface_hub.utils import EntryNotFoundError

    try:
        return list(hf_store.api().list_repo_tree(hf_store.repo_id(), path_in_repo=prefix,
                                                  repo_type="dataset", recursive=False, revision=revision))
    except EntryNotFoundError:
        return []


def list_snapshots():
    head = _private_head()
    return sorted(e.path.removeprefix(ROOT + "/") for e in _entries(ROOT, head) if not hasattr(e, "size"))


def _local_files(study, raw):
    for pattern in PATHS:
        kind, suffix = pattern.split("/", 1)
        root = study if kind == "study" else raw
        for p in root.glob(suffix):
            rel = f"{kind}/{p.relative_to(root).as_posix()}"
            if not PATH_RE.fullmatch(rel) or not p.is_file():
                continue
            if p.resolve() != p or p.is_symlink():
                raise ValueError(f"refused to archive symlink: {rel}")
            yield rel, p


def _file_info(path):
    return {"size": path.stat().st_size, "sha256": sha256_file(path)}


def save(spec, name, *, raw=None):
    """Archive the current, idle study as data only. A snapshot name cannot be reused."""
    from interplab.infra.gpu_pool import pool_liveness

    prefix = _prefix(name)
    data = Study.load(spec, raw=raw)
    study, raw = Path(data.record.folder).resolve(), Path(data.raw.root).resolve()
    state, why = pool_liveness(str(raw))
    if state in ("live", "unclear"):
        raise ValueError(f"archive only after the study has stopped (pool: {why})")
    files = dict(_local_files(study, raw))
    if "study/study.json" not in files or not any(k.startswith("raw/waves/") for k in files):
        raise ValueError("snapshot needs study.json and at least one recorded wave")
    head = _private_head()
    if name in [e.path.removeprefix(ROOT + "/") for e in _entries(ROOT, head)]:
        raise FileExistsError(f"snapshot already exists: {name}; choose a new name")

    previous = hf_sync.read_manifest(str(raw)) or {}
    with tempfile.TemporaryDirectory(prefix="interplab-archive-") as scratch:
        for rel, old in previous.get("files", {}).items():
            dest = f"raw/{rel}"
            if (dest in files or not PATH_RE.fullmatch(dest) or not dest.endswith(".npz")
                    or not old.get("verified") or not old.get("evicted")):
                continue
            if previous.get("repo") and previous["repo"] != hf_store.repo_id():
                raise ValueError("the evicted captures belong to another dataset; select the original dataset first")
            source = f"{previous['prefix']}/{rel}"
            copy = Path(scratch) / dest
            hf_store.download_path(source, str(copy), revision=head)
            if _file_info(copy) != {k: old[k] for k in ("size", "sha256")}:
                raise ValueError(f"evicted capture failed verification: {rel}")
            files[dest] = copy

        manifest = {"schema": SCHEMA, "name": name,
                    "files": {rel: _file_info(path) for rel, path in sorted(files.items())}}
        items = [(str(p), f"{prefix}/{rel}") for rel, p in sorted(files.items())]
        items.append((json.dumps(manifest, indent=2).encode() + b"\n", f"{prefix}/{INDEX}"))
        # A concurrent write invalidates the parent; retry explicitly instead of overwriting another snapshot.
        if _private_head() != head:
            raise ValueError("dataset changed while preparing the snapshot; retry after other uploads finish")
        commit = hf_store.api().create_commit(hf_store.repo_id(), repo_type="dataset", revision="main",
                                              operations=hf_store._ops(items), parent_commit=head,
                                              commit_message=f"Archive Interplab study {name}")
        return commit.commit_url


def restore(name, dest):
    """Download an immutable snapshot revision, verify each file, then expose a local study directory."""
    prefix = _prefix(name)
    dest = Path(os.path.abspath(dest))
    if os.path.lexists(dest):
        raise FileExistsError(f"destination already exists: {dest}")
    head = _private_head()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".interplab-restore-", dir=dest.parent) as staging:
        root = Path(staging) / "snapshot"
        root.mkdir()
        index = root / INDEX
        hf_store.download_path(f"{prefix}/{INDEX}", str(index), revision=head)
        doc = json.loads(index.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("name") != name:
            raise ValueError("invalid snapshot manifest")
        files = doc.get("files")
        if (not isinstance(files, dict) or "study/study.json" not in files
                or not any(rel.startswith("raw/waves/") for rel in files)):
            raise ValueError("snapshot manifest has no study or wave records")
        for rel, entry in files.items():
            if (not PATH_RE.fullmatch(rel) or not isinstance(entry, dict)
                    or type(entry.get("size")) is not int or entry["size"] < 0
                    or not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
                raise ValueError(f"invalid snapshot entry: {rel!r}")
        if sum(e["size"] for e in files.values()) > shutil.disk_usage(root).free:
            raise ValueError("not enough disk space to restore the snapshot")
        for rel, entry in sorted(files.items()):
            path = root / rel
            hf_store.download_path(f"{prefix}/{rel}", str(path), revision=head)
            if _file_info(path) != entry:
                raise ValueError(f"snapshot file failed verification: {rel}")
        # Exclusive directory creation prevents clobbering even an empty destination created during download.
        dest.mkdir(mode=0o700)
        try:
            for path in root.iterdir():
                path.rename(dest / path.name)
        except BaseException:
            shutil.rmtree(dest)
            raise
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    put = sub.add_parser("save", allow_abbrev=False)
    put.add_argument("spec")
    put.add_argument("name")
    put.add_argument("--raw", help="override the study's local raw store path")
    put.add_argument("--confirm-upload", action="store_true",
                     help="allow sending run data, including transcripts and captures, to the configured private dataset")
    sub.add_parser("list", allow_abbrev=False)
    get = sub.add_parser("restore", allow_abbrev=False)
    get.add_argument("name")
    get.add_argument("destination")
    args = parser.parse_args(argv)
    if args.command == "save" and not args.confirm_upload:
        parser.error("save needs --confirm-upload after reviewing the data and the destination's access")
    try:
        if args.command == "save":
            print(save(args.spec, args.name, raw=args.raw))
        elif args.command == "list":
            print(json.dumps(list_snapshots()))
        else:
            print(restore(args.name, args.destination))
    except Exception as exc:
        parser.exit(1, f"hf-history: {hf_sync._redact(str(exc))}\n")


if __name__ == "__main__":
    main()
