"""Small file helpers shared across the repo: JSON read and write, text hashes, file-name slugs.

Stdlib only (numpy is used only if a value needs it), no work at import time. Helpers a GPU host also needs live in
the stdlib-only host modules, which are uploaded as loose files and cannot import this package; import them from
there everywhere: ``nm_orders.atomic_write``, ``nm_orders.sha256_file``, ``nm_orders.sha256_bytes``,
``nm_ids.new_run_id``.

Where the old copies differed, each behavior sits behind a named keyword; the defaults are the first copy's.
"""
import functools
import hashlib
import json
import os


def sha256_text(text):
    """sha256 hex of the text's UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slug(pole_key):
    """A file-name-safe form of a pole key: ``L3/N7:pos`` -> ``L3_N7_pos``."""
    return pole_key.replace("/", "_").replace(":", "_")


def json_default(o):
    """``json`` fallback for numpy scalars and arrays; anything else raises TypeError."""
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:
        pass
    raise TypeError(f"not JSON: {type(o).__name__}")


def write_json(path, obj, once=False, *, trailing_newline=True, tmp_suffix=None):
    """Write ``obj`` as JSON (indent 1, sorted keys, numpy values allowed) atomically, making parent directories.

    ``once``: refuse to replace a file that holds different content (results are new files only; a rerun of the same
    phase rewrites the same bytes). ``trailing_newline`` adds a final ``\\n``; the bare format writes none.
    ``tmp_suffix`` None names the temporary ``<path>.tmp.<pid>``; the bare format uses ``".tmp"``."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    text = json.dumps(obj, indent=1, sort_keys=True, default=json_default) + ("\n" if trailing_newline else "")
    if once and os.path.exists(path):
        with open(path) as f:
            if f.read() != text:
                raise RuntimeError(f"{path} exists with other content; a result is never overwritten")
        return path
    tmp = f"{path}.tmp.{os.getpid()}" if tmp_suffix is None else path + tmp_suffix
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    return path


write_json_bare = functools.partial(write_json, trailing_newline=False, tmp_suffix=".tmp")
write_json_bare.__doc__ = ("write_json in the bare file format: no final newline, temporary file "
                           "<path>.tmp.")


def read_jsonl(path, *, warn=print):
    """The rows of an append-only JSONL file (a reply cache, a call log); [] when it is missing.

    A process killed mid-write (or a full disk) leaves a torn last line. That line is skipped with a warning, and its
    bytes move to ``<path>.torn`` while the file is cut back to its last complete line, so the next append starts on a
    line of its own and a restart goes on. A bad line before the last is real damage and still raises."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        data = f.read()
    rows, good = [], 0
    lines = data.split(b"\n")
    for i, raw in enumerate(lines):
        last = i == len(lines) - 1
        if raw.strip():
            try:
                rows.append(json.loads(raw))
            except ValueError:
                if not (last or (i == len(lines) - 2 and not lines[-1].strip())):
                    raise ValueError(f"{path}: line {i + 1} is not JSON and is not the last line") from None
                warn(f"WARNING: {path}: skipped a torn last line ({len(raw)} bytes, kept in {path}.torn)")
                with open(path + ".torn", "ab") as t:
                    t.write(raw + b"\n")
                with open(path, "r+b") as f:
                    f.truncate(good)
                break
            if last:   # complete JSON without its newline: add it, so the next append starts a new line
                with open(path, "ab") as f:
                    f.write(b"\n")
        good += len(raw) + 1
    return rows


def read_json(path, default=None, *, missing_ok=False):
    """The file's JSON. A missing file returns ``default``; with ``default`` None it raises FileNotFoundError unless
    ``missing_ok`` (then it returns None). Without a default it raises; ``missing_ok`` returns None."""
    if not os.path.exists(path):
        if default is not None or missing_ok:
            return default
        raise FileNotFoundError(path)
    with open(path) as f:
        return json.load(f)
    absolute = os.path.isabs(path)
    rel = os.path.relpath(path, REPO).replace(os.sep, "/") if absolute else os.path.normpath(path).replace(os.sep, "/")
    moved = read_json(MOVED_JSON, {})
    for old in sorted(moved, key=len, reverse=True):
        if rel == old or rel.startswith(old + "/"):
            new = moved[old] + rel[len(old):]
            return os.path.join(REPO, new) if absolute else new
    return path
