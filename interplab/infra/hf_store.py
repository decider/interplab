"""The private Hugging Face dataset that holds a project's results.

    python -m interplab.infra.hf_store create                                   # make the private dataset (no-op if it exists)
    python -m interplab.infra.hf_store upload LOCAL PATH_IN_REPO [--message MSG]
    python -m interplab.infra.hf_store upload-dir LOCAL_DIR PREFIX [--message MSG]

The dataset is the user's own: ``hf_dataset`` in ``settings.json`` or ``INTERPLAB_HF_DATASET`` ("user/name"). It is
created private and nothing here ever makes it public. Reads ``HF_TOKEN`` (write access) on this machine only: the
token never goes to a GPU host. Library helpers for ``interplab/exp/hf_sync.py``: ``upload_pairs``, ``list_paths``,
``download_path``.
"""
import argparse
import os

from interplab.common import settings

CARD = """---
license: other
---

# Private results store

Raw outputs of studies run with the research kit: unit results, activation captures, receipts and reports, one
folder per study. This dataset is private. Do not make it public without the user's decision.
"""


def repo_id():
    """The user's dataset ("user/name"); a clear error when none is set."""
    rid = (settings.hf_dataset() or "").strip()
    user, _, name = rid.partition("/")
    if not user or not name or "/" in name:
        raise SystemExit("no results dataset is set: put \"hf_dataset\": \"<user>/<name>\" in settings.json "
                         "(or set INTERPLAB_HF_DATASET), then run `python -m interplab.infra.hf_store create`")
    return rid


def api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def create():
    """Create the dataset, private. Refuses to go on if an existing dataset of that name is public."""
    rid = repo_id()
    url = api().create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
    info = api().repo_info(rid, repo_type="dataset")
    print(f"{url} private={info.private}")
    if not info.private:
        raise SystemExit(f"{rid} exists and is PUBLIC: results would be visible to everyone. Use another name or make "
                         "it private on the hub first.")


_SEEN_PRIVATE = set()       # datasets this process has already seen to be private


def require_private():
    """Refuse to upload to a dataset that is public. `create` makes the dataset private, but a dataset can be made, or
    made public, on the hub by hand: so every upload asks first (once a process for each dataset)."""
    rid = repo_id()
    if rid in _SEEN_PRIVATE:
        return
    if not api().repo_info(rid, repo_type="dataset").private:
        raise PermissionError(f"refused: the dataset {rid} is PUBLIC, so results would be visible to everyone. Nothing "
                              "was uploaded. Make it private on the hub, or name another dataset, and run again")
    _SEEN_PRIVATE.add(rid)


def _ops(pairs):
    from huggingface_hub import CommitOperationAdd
    return [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=src) for src, dst in pairs]


def upload_files(pairs, message):
    """pairs: list of (local_path_or_bytes, path_in_repo). One commit; prints its link."""
    require_private()
    commit = api().create_commit(repo_id(), repo_type="dataset", operations=_ops(pairs), commit_message=message)
    print(commit.commit_url)


def upload_pairs(pairs, message):
    """``upload_files`` for library callers: one commit, nothing printed, the commit link returned."""
    require_private()
    return api().create_commit(repo_id(), repo_type="dataset", operations=_ops(pairs), commit_message=message).commit_url


def list_paths(prefix):
    """{path_in_repo: size in bytes} of every file under ``prefix`` in the dataset (an empty dict if none)."""
    from huggingface_hub.utils import EntryNotFoundError
    out = {}
    try:
        for e in api().list_repo_tree(repo_id(), path_in_repo=prefix.strip("/"), repo_type="dataset", recursive=True):
            if hasattr(e, "size") and e.size is not None:
                out[e.path] = int(e.size)
    except EntryNotFoundError:
        pass
    return out


def download_path(path_in_repo, dest, *, revision=None):
    """Download one file of the dataset to ``dest`` (atomic rename; the caller checks the sha256) and return ``dest``.

    The file goes into a scratch folder beside ``dest``, never the shared hub cache, and the folder is removed
    afterwards: one copy on disk, none left behind. (Downloads through the shared cache once filled a disk during a
    run.) The scratch folder's name starts with ``.hfdl-``; ``hf_sync.trim_cache`` skips such folders, or it would
    delete a file in mid-download."""
    import shutil
    import tempfile
    from huggingface_hub import hf_hub_download
    parent = os.path.dirname(os.path.abspath(dest)) or "."
    os.makedirs(parent, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix=".hfdl-", dir=parent)
    try:
        src = hf_hub_download(repo_id(), path_in_repo, repo_type="dataset", token=os.environ["HF_TOKEN"],
                              local_dir=scratch, cache_dir=os.path.join(scratch, "hub"),
                              **({"revision": revision} if revision is not None else {}))
        os.replace(src, dest)   # same disk, so a rename: whole file or none
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return dest


def upload_dir(local_dir, prefix, message):
    """Every file under ``local_dir`` to ``prefix/`` in one commit; also writes the dataset's README the first time."""
    pairs = []
    for dirpath, _, files in os.walk(local_dir):
        for f in sorted(files):
            src = os.path.join(dirpath, f)
            pairs.append((src, prefix.rstrip("/") + "/" + os.path.relpath(src, local_dir)))
    if "README.md" not in list_paths(""):
        pairs = [(CARD.encode(), "README.md")] + pairs
    upload_files(pairs, message)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("create")
    up = sub.add_parser("upload")
    up.add_argument("local")
    up.add_argument("path_in_repo")
    up.add_argument("--message", default=None)
    ud = sub.add_parser("upload-dir")
    ud.add_argument("local_dir")
    ud.add_argument("prefix")
    ud.add_argument("--message", default=None)
    a = ap.parse_args()
    if a.cmd == "create":
        create()
    elif a.cmd == "upload-dir":
        upload_dir(a.local_dir, a.prefix, a.message or f"Upload {a.prefix}")
    else:
        upload_files([(a.local, a.path_in_repo)], a.message or f"Upload {a.path_in_repo}")


if __name__ == "__main__":
    main()
