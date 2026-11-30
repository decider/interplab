"""Work orders and results between the sandbox and the GPU job. Stdlib only.

Runs on the host (flat in the job dir, `import nm_orders`) and in the sandbox
(`from studygate.host import nm_orders`). No work at import time.

Files in the job dir (every name the sandbox writes is new; it never replaces or deletes a job-written file):

  orders_<NNNN>.jsonl      sandbox -> host. One order per line: {"order_id": "<NNNN>-<line>", "kind", "args",
                           "config_hash"}; lines count from 1. The last line is {"end": true, "n": N}; the host reads
                           the file only once that line is there (studygate/core/spans.py, runner.py read_spans).
  stop_<NNNN>.txt          sandbox -> host: stop after the current order (any NNNN; one per stop).
  STOP                     sandbox -> host: cut the running order now (CUT_NAME; sent once, by a pool cancel).
                           Handlers that run long batches read it (nm_exp_ops, the pool toy):
                           they end what is open, write what finished and return, so the index follows.
  deadline_<NNNN>.json     sandbox -> host: {"deadline_unix": t}, a later hard deadline after an extension.
  nm_reload_<NNNN>.json    sandbox -> host (hold on fail): between orders, re-import the handler modules from the job dir
                           (code files the sandbox replaced) and remove the cut file; the host answers with
                           nm_reloaded_<NNNN>.json {"ok", "error", "handlers"}. Never matches a result name.
  up_<name>.p<NN>, up_<name>.json
                           sandbox -> host binary upload: parts of at most the chunk size, then a manifest
                           {"name", "bytes", "sha256", "parts": [{"name", "bytes", "sha256"}]} written last.
  nm_<kind>_<order_id>[_<part>].<ext>
                           host -> sandbox results, written atomically, each at most 64 MB (MAX_RESULT_BYTES).
  nm_index_<NNNN>.json     host -> sandbox, after each orders file: every result with sha256 and bytes, every order
                           with its status ("done", "failed", "not_run"), seconds and restarts, and each failure's
                           traceback.
  nm_ckpt_<k>_<part>.npz, nm_ckpt_<k>_index.json
                           host catalog checkpoints, index last.

Every host -> sandbox name starts with `nm_` and ends in one of RESULT_EXTS, so the launch's --fetch patterns
(launch_fetch: `nm_*.<ext>` per extension) keep them all and leave out the host's own nm_*.py files.
"""
import fnmatch
import hashlib
import json
import math
import os
import re
import tempfile
import time

MAX_RESULT_BYTES = 64 * 2 ** 20          # the runner's chunk_mb 64
MAX_JOB_DIR_BYTES = 900_000              # user_data limit in studygate/infra/lambda_session.py
FETCH_PATTERNS = ("nm_*",)               # host.fetch_patterns: every result, index and checkpoint name starts nm_
RESULT_EXTS = ("json", "jsonl", "npz", "npy", "parquet")   # the only result extensions
INDEX_SCHEMA = "studygate.index.v1"
UPLOAD_SCHEMA = "studygate.upload.v1"

KIND_RE = re.compile(r"^[a-z][a-z0-9_]*[a-z0-9]$|^[a-z]$")
PART_RE = re.compile(r"^[A-Za-z0-9-]+$")
EXT_RE = re.compile(r"^(?:" + "|".join(RESULT_EXTS) + r")$")
ORDERS_RE = re.compile(r"^orders_(\d{4})\.jsonl$")
INDEX_RE = re.compile(r"^nm_index_(\d{4})\.json$")
CUT_NAME = "STOP"                        # the mid-order cut file (see the module doc)
STOP_RE = re.compile(r"^stop_(\d{4})\.txt$")
DEADLINE_RE = re.compile(r"^deadline_(\d{4})\.json$")
RELOAD_RE = re.compile(r"^nm_reload_(\d{4})\.json$")
RELOADED_RE = re.compile(r"^nm_reloaded_(\d{4})\.json$")
ORDER_ID_RE = re.compile(r"^(\d{4})-([1-9]\d*)$")
RESULT_RE = re.compile(r"^nm_(?P<kind>[a-z][a-z0-9_]*?)_(?P<order_id>\d{4}-[1-9]\d*)(?:_(?P<part>[A-Za-z0-9-]+))?"
                       r"\.(?P<ext>" + "|".join(RESULT_EXTS) + r")$")
CKPT_RE = re.compile(r"^nm_ckpt_(?P<k>\d+)_(?P<part>[A-Za-z0-9-]+)\.(?P<ext>npz|json)$")
UPLOAD_PART_RE = re.compile(r"^up_(?P<name>[A-Za-z0-9_.-]+)\.p(?P<i>\d{2,})$")
UPLOAD_MANIFEST_RE = re.compile(r"^up_(?P<name>[A-Za-z0-9_.-]+)\.json$")
NAME_SAFE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class OrderFormatError(ValueError):
    """A complete orders or index file that breaks the file format rules."""


# ------------------------------------------------------------------------------------------------------ names
def orders_name(n):
    return f"orders_{_num(n):04d}.jsonl"


def index_name(n):
    return f"nm_index_{_num(n):04d}.json"


def stop_name(n):
    return f"stop_{_num(n):04d}.txt"


def deadline_name(n):
    return f"deadline_{_num(n):04d}.json"


def reload_name(n):
    return f"nm_reload_{_num(n):04d}.json"


def reloaded_name(n):
    return f"nm_reloaded_{_num(n):04d}.json"


def order_id(n, line):
    if not isinstance(line, int) or line < 1:
        raise ValueError("order lines count from 1")
    return f"{_num(n):04d}-{line}"


def _num(n):
    if not isinstance(n, int) or not 1 <= n <= 9999:
        raise ValueError(f"orders file number {n!r} must be 1..9999")
    return n


def result_name(kind, oid, part=None, ext="json"):
    """nm_<kind>_<order_id>[_<part>].<ext>."""
    if not KIND_RE.match(kind or ""):
        raise ValueError(f"bad order kind {kind!r}")
    if not ORDER_ID_RE.match(oid or ""):
        raise ValueError(f"bad order id {oid!r}")
    if part is not None and not PART_RE.match(part):
        raise ValueError(f"bad result part {part!r}: letters, digits and '-' only")
    if not EXT_RE.match(ext or ""):
        raise ValueError(f"bad extension {ext!r}: one of {RESULT_EXTS}")
    name = f"nm_{kind}_{oid}" + (f"_{part}" if part else "") + f".{ext}"
    got = parse_result_name(name)
    if not got or got["kind"] != kind or got["order_id"] != oid or got["part"] != part:   # kind ending in _NNNN-N
        raise ValueError(f"result name {name!r} does not parse back")
    return name


def parse_result_name(name):
    m = RESULT_RE.match(name)
    return dict(kind=m["kind"], order_id=m["order_id"], part=m["part"], ext=m["ext"]) if m else None


def ckpt_name(k, part, ext="npz"):
    """nm_ckpt_<k>_<part>.<ext> (checkpoints); part 'index' with ext 'json' is the checkpoint's index."""
    name = f"nm_ckpt_{int(k)}_{part}.{ext}"
    if not CKPT_RE.match(name):
        raise ValueError(f"bad checkpoint name {name!r}")
    return name


def launch_fetch(patterns=FETCH_PATTERNS):
    """The launch's --fetch patterns: `nm_*` becomes one pattern per result extension, so the side fetcher and the
    end-of-run retrieval keep every result, index and checkpoint (nm_index_*.json, nm_ckpt_*.npz and .json) but
    not the host's own code (nm_job.py and the other host files match `nm_*` too). Other patterns pass unchanged."""
    out = []
    for p in patterns:
        out += [f"nm_*.{e}" for e in RESULT_EXTS] if p == "nm_*" else [p]
    return out


FETCH = tuple(launch_fetch())


def is_fetched(name, patterns=FETCH):
    """True if the side fetcher and the end-of-run retrieval keep this name (fnmatch, as lambda_session.py does)."""
    return ".tmp" not in name and any(fnmatch.fnmatch(name, p) for p in patterns)


# ------------------------------------------------------------------------------------------------------ files
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj):
    """sha256 of an object's canonical JSON (sorted keys, no spaces): the same rows give the same id on host and sandbox."""
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path, data, tmp_name=None, fsync=True):
    """Write bytes or text to path through a temporary name and a rename, so a crash leaves the old file or the new
    one. ``tmp_name``: the temporary file's path, or a function path -> that path (default ``<path>.tmp.<pid>``;
    nm_catalog names it ``tmp_<name>`` so it stays outside the ``nm_*`` pattern until whole). ``fsync``: flush the data
    to disk before the rename."""
    tmp = (tmp_name(path) if callable(tmp_name) else tmp_name) or f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data.encode() if isinstance(data, str) else data)
        if fsync:
            fh.flush()
            os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def atomic_json(path, obj):
    """``json.dumps(obj)`` (compact) to ``path`` through ``<path>.tmp`` without fsync: the runner jobs' status and
    result files, byte for byte as their old copy wrote them."""
    return atomic_write(path, json.dumps(obj), tmp_name=path + ".tmp", fsync=False)


# ------------------------------------------------------------------------------------------------------ orders
def make_orders(n, orders, config_hash):
    """Order dicts for orders file n from [(kind, args), ...]; order_id '<NNNN>-<line>', lines from 1."""
    out = []
    for i, (kind, args) in enumerate(orders, 1):
        if not KIND_RE.match(kind or ""):
            raise ValueError(f"bad order kind {kind!r}")
        if not isinstance(args, dict):
            raise ValueError("order args must be an object")
        out.append({"order_id": order_id(n, i), "kind": kind, "args": args, "config_hash": config_hash})
    return out


def orders_text(n, orders):
    """The orders file's text: one order per line, then {"end": true, "n": N}."""
    lines = [json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False) for o in orders]
    for i, o in enumerate(orders, 1):
        if o.get("order_id") != order_id(n, i):
            raise ValueError(f"order {i} of file {n} has id {o.get('order_id')!r}")
    lines.append(json.dumps({"end": True, "n": len(orders)}))
    return "\n".join(lines) + "\n"


def parse_orders(text, n):
    """The orders of a complete file, or None while it is incomplete (no end line, or n does not match).

    A complete file that breaks the format rules raises OrderFormatError, so the host records it as failed instead of waiting."""
    try:
        lines = [json.loads(x) for x in text.splitlines() if x.strip()]
    except ValueError:
        return None   # a partly written file
    if not lines or not isinstance(lines[-1], dict) or lines[-1].get("end") is not True or \
            lines[-1].get("n") != len(lines) - 1:
        return None
    orders = lines[:-1]
    for i, o in enumerate(orders, 1):
        if not isinstance(o, dict) or o.get("order_id") != order_id(n, i):
            raise OrderFormatError(f"line {i}: order_id must be {order_id(n, i)}")
        if not KIND_RE.match(str(o.get("kind", ""))) or not isinstance(o.get("args"), dict) or \
                not isinstance(o.get("config_hash"), str):
            raise OrderFormatError(f"line {i}: needs kind, args (object) and config_hash")
    return orders


def read_orders(path):
    """parse_orders for a file on disk; None if it does not exist yet."""
    m = ORDERS_RE.match(os.path.basename(path))
    if not m:
        raise ValueError(f"{path} is not an orders file name")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return parse_orders(fh.read(), int(m.group(1)))


def list_numbered(names, regex):
    """Sorted file numbers of the names that match regex (group 1 is the number)."""
    return sorted(int(m.group(1)) for m in (regex.match(x) for x in names) if m)


# ------------------------------------------------------------------------------------------------------ index
def make_index(n, orders_status, results, config_hash, run_id, model_key, extra=None):
    """The nm_index_<NNNN>.json document. results: [{"name", "order_id", "kind", "sha256", "bytes"}];
    orders_status: [{"order_id", "kind", "status", "seconds", "restarts", "results": [...], "traceback"?}]."""
    failed = [dict(order_id=o["order_id"], kind=o["kind"], traceback=o.get("traceback", ""))
              for o in orders_status if o["status"] == "failed"]
    doc = dict(schema=INDEX_SCHEMA, orders_file=orders_name(n), n_orders=len(orders_status), run_id=run_id,
               config_hash=config_hash, model_key=model_key, orders=orders_status, results=results, failed=failed,
               written_at=time.time())
    doc.update(extra or {})
    return doc


def check_index(doc, n=None):
    """Problems with an index document (empty list when valid)."""
    out = []
    if doc.get("schema") != INDEX_SCHEMA:
        out.append("schema")
    if n is not None and doc.get("orders_file") != orders_name(n):
        out.append("orders_file")
    seen = set()
    for r in doc.get("results", []):
        if not parse_result_name(r.get("name", "")) and not CKPT_RE.match(r.get("name", "")):
            out.append(f"result name {r.get('name')!r}")
        if not is_fetched(r.get("name", "")):
            out.append(f"result {r.get('name')!r} does not match {FETCH}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(r.get("sha256", ""))) or not isinstance(r.get("bytes"), int):
            out.append(f"result {r.get('name')!r} lacks sha256 or bytes")
        elif r["bytes"] > MAX_RESULT_BYTES:
            out.append(f"result {r['name']!r} is above {MAX_RESULT_BYTES} bytes")
        if r.get("name") in seen:
            out.append(f"result {r.get('name')!r} listed twice")
        seen.add(r.get("name"))
    for o in doc.get("orders", []):
        if o.get("status") not in ("done", "failed", "not_run"):
            out.append(f"order {o.get('order_id')} status {o.get('status')!r}")
    return out


def verify_results(doc, directory):
    """{name: True/False} for each indexed result present in directory: does its sha256 and size match."""
    out = {}
    for r in doc.get("results", []):
        p = os.path.join(directory, r["name"])
        if os.path.exists(p):
            out[r["name"]] = os.path.getsize(p) == r["bytes"] and sha256_file(p) == r["sha256"]
    return out


# ------------------------------------------------------------------------------------------------------ uploads
def upload_files(name, data, chunk_bytes):
    """[(file name, bytes)] that send `data` to the host as new files: parts first, the manifest last."""
    if not NAME_SAFE_RE.match(name):
        raise ValueError(f"bad upload name {name!r}")
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    parts = [(f"up_{name}.p{i:02d}", data[k:k + chunk_bytes])
             for i, k in enumerate(range(0, max(len(data), 1), chunk_bytes))]
    man = dict(schema=UPLOAD_SCHEMA, name=name, bytes=len(data), sha256=sha256_bytes(data),
               parts=[dict(name=p, bytes=len(b), sha256=sha256_bytes(b)) for p, b in parts])
    return parts + [(f"up_{name}.json", json.dumps(man, sort_keys=True).encode())]


def read_upload(directory, name):
    """The verified bytes of an uploaded file, or None until its manifest and every part are there and match."""
    mp = os.path.join(directory, f"up_{name}.json")
    if not os.path.exists(mp):
        return None
    try:
        with open(mp) as fh:
            man = json.load(fh)
    except ValueError:
        return None
    chunks = []
    for p in man.get("parts", []):
        pp = os.path.join(directory, p["name"])
        if not os.path.exists(pp) or os.path.getsize(pp) != p["bytes"]:
            return None
        with open(pp, "rb") as fh:
            b = fh.read()
        if sha256_bytes(b) != p["sha256"]:
            return None
        chunks.append(b)
    data = b"".join(chunks)
    return data if len(data) == man.get("bytes") and sha256_bytes(data) == man.get("sha256") else None


def assemble_upload(directory, name, expected_bytes, expected_sha256, *, destination=None,
                    buffer_bytes=1 << 20, deadline_unix=None):
    """Verify an upload against external pins and atomically publish it without loading all bytes.

    Return the destination path, or None while the manifest/any part is missing or the manifest is torn.
    Complete invalid metadata/data raises ValueError. A matching existing destination is reused after
    verification; a conflicting destination is never overwritten. Parts and manifests cannot be symlinks.
    """
    if not isinstance(name, str) or not NAME_SAFE_RE.fullmatch(name) or name in (".", ".."):
        raise ValueError("unsafe upload name")
    if type(expected_bytes) is not int or expected_bytes < 0 or not isinstance(expected_sha256, str) or \
            not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("upload requires an expected byte count and SHA256")
    if type(buffer_bytes) is not int or buffer_bytes < 1:
        raise ValueError("buffer_bytes must be positive")
    if deadline_unix is not None and not math.isfinite(deadline_unix):
        raise ValueError("deadline must be finite")
    destination = os.fspath(destination) if destination is not None else os.path.join(directory, name)

    def check_deadline():
        if deadline_unix is not None and time.time() >= deadline_unix:
            raise TimeoutError("upload assembly deadline reached")

    def verify_existing():
        if os.path.islink(destination) or not os.path.isfile(destination):
            raise ValueError("upload destination is not a regular file")
        whole = hashlib.sha256()
        size = 0
        with open(destination, "rb") as fh:
            while True:
                check_deadline()
                data = fh.read(buffer_bytes)
                if not data:
                    break
                whole.update(data)
                size += len(data)
        if size != expected_bytes or whole.hexdigest() != expected_sha256:
            raise ValueError("existing upload destination does not match pins")
        return destination

    check_deadline()
    if os.path.lexists(destination):
        return verify_existing()
    mp = os.path.join(directory, f"up_{name}.json")
    if os.path.islink(mp):
        raise ValueError("upload manifest cannot be a symlink")
    try:
        with open(mp) as fh:
            manifest = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or manifest.get("schema") != UPLOAD_SCHEMA or \
            manifest.get("name") != name or type(manifest.get("bytes")) is not int or \
            manifest["bytes"] != expected_bytes or manifest.get("sha256") != expected_sha256:
        raise ValueError("upload manifest does not match schema/name/pins")
    parts = manifest.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("upload manifest requires parts")
    total = 0
    for i, part in enumerate(parts):
        if not isinstance(part, dict) or part.get("name") != f"up_{name}.p{i:02d}" or \
                type(part.get("bytes")) is not int or part["bytes"] < 0 or \
                not isinstance(part.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"]):
            raise ValueError("invalid upload part metadata/order")
        if part["bytes"] == 0 and not (expected_bytes == 0 and len(parts) == 1):
            raise ValueError("empty part in a nonempty upload")
        total += part["bytes"]
    if total != expected_bytes:
        raise ValueError("upload part sizes do not match pins")
    for part in parts:
        pp = os.path.join(directory, part["name"])
        if os.path.islink(pp):
            raise ValueError("upload part cannot be a symlink")
        if not os.path.exists(pp):
            return None
        if not os.path.isfile(pp) or os.path.getsize(pp) != part["bytes"]:
            raise ValueError("upload part size/type mismatch")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".upload-", dir=os.path.dirname(destination) or ".",
                                         delete=False) as out:
            tmp = out.name
            whole = hashlib.sha256()
            written = 0
            for part in parts:
                digest = hashlib.sha256()
                size = 0
                with open(os.path.join(directory, part["name"]), "rb") as fh:
                    while True:
                        check_deadline()
                        data = fh.read(buffer_bytes)
                        if not data:
                            break
                        size += len(data)
                        if size > part["bytes"]:
                            raise ValueError("upload part grew during assembly")
                        digest.update(data)
                        whole.update(data)
                        out.write(data)
                if size != part["bytes"] or digest.hexdigest() != part["sha256"]:
                    raise ValueError("upload part hash/size mismatch")
                written += size
            if written != expected_bytes or whole.hexdigest() != expected_sha256:
                raise ValueError("assembled upload does not match pins")
            out.flush()
            os.fsync(out.fileno())
        check_deadline()
        try:
            # A hard link publishes the complete file atomically without overwriting a racing writer.
            os.link(tmp, destination)
        except FileExistsError:
            return verify_existing()
        return destination
    finally:
        if tmp is not None:
            os.unlink(tmp)
