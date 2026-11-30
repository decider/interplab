"""One GPU path. Only ``interplab/infra/gpu_pool.py`` opens hosts with ``gpu_transport.HostSession``.

The modules in ``FROZEN`` are not migrated (a different job type); no new code may use
``HostSession`` directly. A new module that needs a GPU host uses ``gpu_pool.Pool`` (a unit list on 1..N GPUs) or
``gpu_pool.OrderSession`` (one order at a time on one GPU), or ``interplab.exp``.
"""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OWNERS = {
    "interplab/infra/gpu_transport.py",    # defines it
    "interplab/infra/gpu_pool.py",         # the one path: pool workers and OrderSession
}
FROZEN = {
    "interplab/infra/shared_host.py",                       # one host for several studies in turn
}


def _uses_host_session(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "HostSession" for a in node.names):
            return True
        if isinstance(node, ast.Attribute) and node.attr == "HostSession":
            return True
    return False


def _modules():
    for base in ("interplab", "studies", "scripts"):
        for dirpath, dirnames, files in os.walk(os.path.join(ROOT, base)):   # a missing folder walks nothing
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git")]
            for f in files:
                if f.endswith(".py"):
                    p = os.path.join(dirpath, f)
                    yield os.path.relpath(p, ROOT).replace(os.sep, "/"), p


def test_only_gpu_pool_and_frozen_modules_use_host_session():
    users = {rel for rel, p in _modules() if _uses_host_session(p)}
    new = sorted(users - OWNERS - FROZEN)
    assert not new, (f"{new} use gpu_transport.HostSession directly. Use gpu_pool.Pool, gpu_pool.OrderSession or "
                     "interplab.exp instead (interplab/exp/ARCHITECTURE.md, 'How the single-GPU path is removed').")


def test_frozen_list_is_current():
    """A frozen module that stops using HostSession (migrated or deleted) leaves the list, so it cannot grow back."""
    users = {rel for rel, p in _modules() if _uses_host_session(p)}
    assert sorted(FROZEN - users) == []
    assert "interplab/infra/gpu_pool.py" in users


def test_the_scan_sees_an_import_and_an_attribute_use(tmp_path):
    """The check itself works: both ways of reaching ``HostSession`` are found, an unrelated module is not."""
    a, b, c = tmp_path / "a.py", tmp_path / "b.py", tmp_path / "c.py"
    a.write_text("from interplab.infra.gpu_transport import HostSession\n")
    b.write_text("from interplab.infra import gpu_transport as GT\nx = GT.HostSession\n")
    c.write_text("from interplab.infra import gpu_pool\n")
    assert _uses_host_session(str(a)) and _uses_host_session(str(b)) and not _uses_host_session(str(c))
