"""Host-file rules and the config entries (stdlib only).

No host file imports `studygate`, reads a credential variable or does work at import time; siblings are imported by
bare name on the host (flat job dir) and relatively in the sandbox. Every config entry has value, status and source.
"""
import ast
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOST = ROOT / "studygate" / "host"
STDLIB_ONLY = {"nm_ids.py"}
KEY_WORDS = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|LAMBDA_CLOUD)", re.I)
ALLOWED_TOP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)


def host_files():
    return sorted(HOST.glob("nm_*.py"))


@pytest.mark.parametrize("path", host_files(), ids=lambda p: p.name)
def test_host_file_rules(path):
    src = path.read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] == "studygate" for a in node.names), path.name
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "studygate", path.name
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            parent_src = ast.get_source_segment(src, node) or ""
            assert "os" in parent_src
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not (KEY_WORDS.search(node.value) and node.value.isupper()), (path.name, node.value)
    # environment reads: only the smoke-test switch and the launch's deadline are allowed (never a key)
    for m in re.finditer(r"os\.(?:environ(?:\.get)?|getenv)\(?\[?\s*['\"]([A-Z_]+)['\"]", src):
        assert m.group(1) in ("STUDYGATE_TEST", "STUDYGATE_DEADLINE_UNIX"), (path.name, m.group(1))
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue                                                     # docstring
        if isinstance(node, ast.If):
            test = ast.get_source_segment(src, node.test)
            assert test in ("__package__", "__name__ == \"__main__\"", "__name__ == '__main__'"), (path.name, test)
            continue
        if isinstance(node, ast.Try):
            continue
        assert isinstance(node, ALLOWED_TOP), (path.name, ast.dump(node)[:80])
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for call in ast.walk(node):
                if isinstance(call, ast.Call):
                    name = ast.get_source_segment(src, call.func)
                    assert name in ("frozenset", "re.compile", "dict", "tuple", "set", "os.path.dirname",
                                    "os.path.abspath", "os.path.join", "object", '"|".join', "launch_fetch"), (path.name, name)   # launch_fetch only builds strings
    if path.name in STDLIB_ONLY:
        for node in ast.walk(tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            for m in mods:
                assert m.split(".")[0] in ("datetime", "hashlib", "json", "math", "os", "re", "random", "typing",
                                           "nm_ids"), (path.name, m)


def test_config_entries():
    cfg = json.loads((ROOT / "studygate" / "config" / "host_config.json").read_text())
    for k, e in cfg.items():
        assert set(e) == {"value", "status", "source"}, k
        assert e["status"] in ("default", "provisional", "frozen") and e["source"], k
    for k in ("pins.torch", "pins.transformers", "pins.host_packages", "model.default", "model.tiny", "model.study",
              "model.run", "job.max_restarts", "job.checkpoint_keep", "pool.tick_seconds", "exp.op_modules"):
        assert k in cfg, k
    pkgs = cfg["pins.host_packages"]["value"]
    assert f"torch=={cfg['pins.torch']['value']}" in pkgs
    assert f"transformers=={cfg['pins.transformers']['value']}" in pkgs
