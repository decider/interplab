"""Load and check the host config, and compute its hash. Stdlib only.

Runs on the GPU host (flat in the job dir, imported as `import nm_config`) and in the sandbox
(`from interplab.host import nm_config`). It does no work at import time.

The file is `interplab/config/host_config.json`: one object whose every key is an entry
    "<section>.<name>": {"value": ..., "status": "default" | "provisional" | "frozen", "source": "<why>"}
(tests/test_host_files.py checks the shape). Rules:

- Every threshold, k, cap, prompt list and pin is one entry. Code reads values only from here: `cfg["controls.n_sets"]`.
  An unknown name raises KeyError; there are no silent defaults.
- With INTERPLAB_TEST=1 the values of the entry `test.values` ({name: value}) replace those entries' values (smaller
  lengths and waits, as interplab/core/runner.py does). Nothing else changes a value except explicit overrides.
- `model.run` names the pin entry a run loads (`model.default`, or `model.tiny` in CPU smoke tests); model_pin()
  returns it with its model key and its expected shape from `model.shapes`.
- `config_hash` is the first 16 hex digits of the sha256 of the effective values (name -> value, canonical JSON).
  Status and source do not enter it: freezing a provisional value without changing it keeps the hash, and any
  changed value changes it. The hash goes into `runs`, `experiments`, every graph JSON and every work order.
- The sandbox writes the effective config (test values and overrides applied) into the job dir with `to_doc()`, so
  the host computes the same hash from the same values.
"""
import copy
import hashlib
import json
import os
import re

if __package__:
    from .nm_ids import model_key
else:
    from nm_ids import model_key

STATUSES = ("default", "provisional", "frozen")
ENTRY_KEYS = {"value", "status", "source"}
NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$")
SHA40 = re.compile(r"^[0-9a-f]{40}$")
TEST_KEY = "test.values"
_MISSING = object()


def canonical(obj):
    """Canonical JSON bytes: sorted keys, no spaces, plain ASCII."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def config_hash(values):
    """16 hex digits of sha256 over the canonical JSON of {name: value}."""
    return hashlib.sha256(canonical(values)).hexdigest()[:16]


def is_pinned(revision):
    return isinstance(revision, str) and bool(SHA40.match(revision))


def entry_value(e):
    return e["value"] if isinstance(e, dict) else e


def check(doc):
    """Problems with a config document, as a list of strings (empty when it is valid)."""
    if not isinstance(doc, dict) or not doc:
        return ["config is not a non-empty object of entries"]
    out = []
    for name, e in doc.items():
        if not NAME_RE.match(name):
            out.append(f"{name}: name is not dotted lower-case (section.name)")
        if not isinstance(e, dict) or set(e) != ENTRY_KEYS:
            out.append(f"{name}: an entry has exactly value, status and source")
            continue
        if e["status"] not in STATUSES:
            out.append(f"{name}: status {e['status']!r} not in {STATUSES}")
        if not isinstance(e["source"], str) or not e["source"].strip():
            out.append(f"{name}: source must be a non-empty string")
        try:
            canonical(e["value"])
        except (TypeError, ValueError) as err:
            out.append(f"{name}: value is not plain JSON ({err})")
        v = e["value"]
        if name.startswith("model.") and isinstance(v, dict) and "repo" in v:   # a model pin must name a commit, not a branch
            for k in ("revision", "tokenizer_revision"):
                if k in v and not is_pinned(v[k]):
                    out.append(f"{name}: {k} is not a 40-hex commit")
    if "model.run" in doc:
        target = entry_value(doc["model.run"])
        pin = entry_value(doc.get(target, {})) if isinstance(target, str) else None
        if not isinstance(pin, dict) or "repo" not in pin or not is_pinned(pin.get("revision")):
            out.append(f"model.run names {target!r}, which is not a pinned model entry")
    if TEST_KEY in doc and isinstance(doc[TEST_KEY], dict):
        unknown = sorted(set(entry_value(doc[TEST_KEY]) or {}) - set(doc))
        if unknown:
            out.append(f"{TEST_KEY} names unknown entries {unknown}")
    return out


class Config:
    """Effective config values. `cfg[name]` reads a value; `cfg.hash` is the config hash."""

    def __init__(self, doc, test=False, overrides=None):
        problems = check(doc)
        if problems:
            raise ValueError("config invalid:\n  " + "\n  ".join(problems))
        self.doc = doc
        self.test = bool(test)
        self.overrides = dict(overrides or {})
        vals = {name: e["value"] for name, e in doc.items()}
        if self.test and TEST_KEY in vals:
            vals.update(vals[TEST_KEY])
        for name, v in self.overrides.items():
            if name not in vals:
                raise KeyError(f"override of unknown config entry {name!r}")
            vals[name] = v
        self.values = vals
        if self.overrides:   # an override must keep the document valid (e.g. model.run must name a pinned model)
            problems = check(self.to_doc())
            if problems:
                raise ValueError("config invalid after overrides:\n  " + "\n  ".join(problems))
        self.hash = config_hash(vals)

    def __getitem__(self, name):
        try:
            return self.values[name]
        except KeyError:
            raise KeyError(f"no config entry {name!r}; add it to config/host_config.json with value, status and "
                           "source") from None

    def __contains__(self, name):
        return name in self.values

    def get(self, name, default=_MISSING):
        if name in self.values:
            return self.values[name]
        if default is _MISSING:
            return self[name]
        return default

    def value(self, name):
        """cfg.value(name) == cfg[name], the reader that study code calls on a Config."""
        return self[name]

    def entry(self, name):
        return dict(self.doc[name], value=self[name])

    def section(self, prefix):
        """{rest_of_name: value} for every entry under `prefix.`"""
        p = prefix.rstrip(".") + "."
        return {k[len(p):]: v for k, v in self.values.items() if k.startswith(p)}

    def model_pin(self):
        """The pin `model.run` names: {repo, revision, tokenizer_repo, tokenizer_revision, key, shape}."""
        pin = dict(self[self["model.run"]])
        pin.setdefault("tokenizer_repo", pin["repo"])
        pin.setdefault("tokenizer_revision", pin["revision"])
        pin["key"] = model_key(pin["repo"], pin["revision"])
        pin["shape"] = (self.get("model.shapes", {}) or {}).get(pin["key"])
        return pin

    def to_doc(self):
        """The effective document: every entry with its effective value. Its hash equals self.hash."""
        return {name: dict(e, value=self.values[name]) for name, e in self.doc.items()}

    def write(self, path):
        """Write the effective document atomically (for the job dir)."""
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.to_doc(), fh, indent=1, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
        return path


# ---- raw-document readers (moved from harness/cfg.py; local code reads entries, values and flat dicts alike) -------
def val(cfg, key):
    """The value of one entry of a raw document, a :class:`Config` or a flat {name: value} dict (a host order's
    ``args['cfg']``); raises KeyError for a missing key, so no number ever falls back to a code default."""
    e = cfg[key]
    return e["value"] if isinstance(e, dict) and "value" in e and "status" in e else e


def values(cfg, keys):
    """A flat {key: value} dict, the form a host order carries in args['cfg']."""
    return {k: val(cfg, k) for k in keys}


def with_value(doc, key, value):
    """A copy of a raw document with one value changed (status and source kept); an unknown key becomes a new
    ``default`` entry with source ``override``."""
    out = copy.deepcopy(doc)
    e = out.get(key)
    if isinstance(e, dict) and "status" in e:
        e["value"] = value
    else:
        out[key] = {"value": value, "status": "default", "source": "override"}
    return out


def load_doc(path=None, overrides=None):
    """The raw config document (default :func:`default_path`), then ``overrides`` (key -> value) applied with
    :func:`with_value`. Unlike :func:`load` it neither checks the document nor applies test values."""
    with open(path or default_path()) as f:
        doc = json.load(f)
    for k, v in (overrides or {}).items():
        doc = with_value(doc, k, v)
    return doc


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"duplicate config keys {dup}")
    return dict(pairs)


def load(path, test=None, overrides=None):
    """Load and check a config file. test=None reads INTERPLAB_TEST=1 from the environment."""
    with open(path) as fh:
        doc = json.load(fh, object_pairs_hook=_no_duplicates)
    if test is None:
        test = os.environ.get("INTERPLAB_TEST") == "1"
    return Config(doc, test=test, overrides=overrides)


def default_path():
    """config/host_config.json beside this package in the repo, or host_config.json beside this file on the host."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(os.path.dirname(here), "config", "host_config.json"), os.path.join(here, "host_config.json")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("host_config.json not found")
