"""A study's own operations: the sandbox-side checks (interplab/exp/ops.py ``plugin_problems``), the host-side loader
(interplab/host/nm_exp_ops.py ``load_plugins``, batch ops) and the example study that brings its own op
(studies/surprisal_demo)."""
import os
import sys
import textwrap

import pytest

from interplab.exp import ops as O
from interplab.host import nm_exp_ops as H

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(KIT, "studies", "surprisal_demo")

GOOD = '''
def op_double(unit, ctx):
    return dict(value=unit["args"]["x"] * 2), None


EXP_OPS = {"double": op_double}
'''


def write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return str(p)


@pytest.fixture
def plugin_state():
    """``load_plugins`` keeps module-level state (OPS, BATCH_OPS, PLUGINS, and the module in sys.modules): restore it."""
    ops, batch, plugins, mods = dict(H.OPS), dict(H.BATCH_OPS), dict(H.PLUGINS), set(sys.modules)
    registry = dict(O.OPS)
    yield
    for table, saved in ((H.OPS, ops), (H.BATCH_OPS, batch), (H.PLUGINS, plugins), (O.OPS, registry)):
        table.clear()
        table.update(saved)
    for name in set(sys.modules) - mods:
        if name.startswith("plug_"):
            del sys.modules[name]


# ------------------------------------------------------------------------------------------------ plugin_problems
def test_a_good_op_file_has_no_problem(tmp_path):
    assert O.plugin_problems([write(tmp_path, "my_ops.py", GOOD)]) == []
    assert O.plugin_problems([]) == []


def test_a_missing_file_is_named(tmp_path):
    msgs = O.plugin_problems([str(tmp_path / "gone_ops.py")])
    assert len(msgs) == 1 and "does not exist" in msgs[0] and "gone_ops.py" in msgs[0]


def test_a_name_that_shadows_a_host_file_is_refused(tmp_path):
    for name in ("nm_job.py", "nm_exp_ops.py", "runner.py", "spec.py", "job.py"):
        msgs = O.plugin_problems([write(tmp_path, name, GOOD)])
        assert len(msgs) == 1 and "already used by a host file" in msgs[0], name


def test_two_files_with_one_module_name_are_refused(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    msgs = O.plugin_problems([write(tmp_path / "a", "same_ops.py", GOOD), write(tmp_path / "b", "same_ops.py", GOOD)])
    assert len(msgs) == 1 and "same_ops" in msgs[0] and "rename it" in msgs[0]


def test_a_file_with_no_ops_table_is_refused(tmp_path):
    msgs = O.plugin_problems([write(tmp_path, "empty_ops.py", "def op_x(unit, ctx):\n    return {}, None\n")])
    assert len(msgs) == 1 and "neither EXP_OPS nor EXP_BATCH_OPS" in msgs[0]


def test_a_batch_table_alone_is_enough(tmp_path):
    body = "def batch(units, ctx, emit):\n    pass\n\n\nEXP_BATCH_OPS = {'b': batch}\n"
    assert O.plugin_problems([write(tmp_path, "batch_ops.py", body)]) == []


def test_a_file_that_does_not_parse_or_has_a_bad_name(tmp_path):
    msgs = O.plugin_problems([write(tmp_path, "broken_ops.py", "def (:\n")])
    assert any("does not parse" in m for m in msgs)
    msgs = O.plugin_problems([write(tmp_path, "my-ops.py", GOOD)])
    assert any("Python identifier" in m for m in msgs)
    msgs = O.plugin_problems([write(tmp_path, "notes.txt", GOOD)])
    assert any("needs a .py name" in m for m in msgs)


def test_plugin_problems_never_imports_the_file(tmp_path):
    marker = tmp_path / "ran"
    body = f"open({str(marker)!r}, 'w').write('x')\nEXP_OPS = {{}}\n"
    assert O.plugin_problems([write(tmp_path, "side_ops.py", body)]) == []
    assert not marker.exists()


def test_module_name_is_the_file_name_without_py():
    assert O.module_name("/x/y/my_ops.py") == "my_ops"


# ------------------------------------------------------------------------------------------------ load_plugins
def test_load_plugins_adds_the_ops_from_a_path(tmp_path, plugin_state):
    p = write(tmp_path, "plug_double.py", GOOD)
    assert "double" not in H.OPS
    assert H.load_plugins(["plug_double"], {"plug_double": p}) == ["double"]
    assert "double" in H.OPS and "plug_double" in H.PLUGINS and "double" not in H.BATCH_OPS
    res, arrays = H.OPS["double"](dict(args=dict(x=21)), None)
    assert res == dict(value=42) and arrays is None
    res, arrays = H.run_unit(dict(unit_id="u1", op="double", arm="a", args=dict(x=2)), None)
    assert res["status"] == "ok" and res["value"] == 4 and res["unit_id"] == "u1"


def test_loading_the_same_module_twice_is_a_no_op(tmp_path, plugin_state):
    p = write(tmp_path, "plug_twice.py", GOOD)
    assert H.load_plugins(["plug_twice"], {"plug_twice": p}) == ["double"]
    mod = H.PLUGINS["plug_twice"]
    assert H.load_plugins(["plug_twice"], {"plug_twice": p}) == []
    assert H.PLUGINS["plug_twice"] is mod
    assert H.load_plugins([]) == [] and H.load_plugins(None) == []


def test_a_plugin_may_not_redefine_a_builtin_op(tmp_path, plugin_state):
    p = write(tmp_path, "plug_clash.py", "EXP_OPS = {'echo': lambda unit, ctx: ({}, None)}\n")
    before = H.OPS["echo"]
    with pytest.raises(ValueError, match="'echo' is already defined"):
        H.load_plugins(["plug_clash"], {"plug_clash": p})
    assert H.OPS["echo"] is before and "plug_clash" not in H.PLUGINS


def test_a_clash_adds_none_of_the_modules_ops(tmp_path, plugin_state):
    body = "def f(unit, ctx):\n    return {}, None\n\n\nEXP_OPS = {'fresh': f, 'generate': f}\n"
    p = write(tmp_path, "plug_half.py", body)
    with pytest.raises(ValueError, match="generate"):
        H.load_plugins(["plug_half"], {"plug_half": p})
    assert "fresh" not in H.OPS


def test_a_plugin_may_not_redefine_another_plugins_op(tmp_path, plugin_state):
    a = write(tmp_path, "plug_a.py", GOOD)
    b = write(tmp_path, "plug_b.py", GOOD)
    H.load_plugins(["plug_a"], {"plug_a": a})
    with pytest.raises(ValueError, match="'double' is already defined"):
        H.load_plugins(["plug_b"], {"plug_b": b})
    assert "plug_b" not in H.PLUGINS


def test_a_module_without_a_table_is_refused(tmp_path, plugin_state):
    p = write(tmp_path, "plug_none.py", "X = 1\n")
    with pytest.raises(ValueError, match="neither EXP_OPS nor EXP_BATCH_OPS"):
        H.load_plugins(["plug_none"], {"plug_none": p})
    assert "plug_none" not in H.PLUGINS


def test_a_module_is_found_by_bare_name_when_no_path_is_given(tmp_path, plugin_state, monkeypatch):
    write(tmp_path, "plug_bare.py", GOOD)
    monkeypatch.syspath_prepend(str(tmp_path))          # on the GPU host the files sit flat beside nm_exp_ops
    assert H.load_plugins(["plug_bare"]) == ["double"]


def test_the_config_names_the_op_modules(plugin_state):
    from types import SimpleNamespace
    assert H._cfg_plugins(SimpleNamespace(cfg={"exp.op_modules": ["a", "b"]})) == ["a", "b"]
    assert H._cfg_plugins(SimpleNamespace(cfg={})) == []
    assert H._cfg_plugins(None) == []


BATCH = '''
def batch_sum(units, ctx, emit):
    total = 0
    for u in units:
        total += u["args"]["x"]
        emit(u, dict(running=total), {"x": __import__("numpy").array([u["args"]["x"]])})


def batch_boom(units, ctx, emit):
    emit(units[0], dict(ok=True))
    raise RuntimeError("planted")


EXP_BATCH_OPS = {"running_sum": batch_sum, "boom": batch_boom}
'''


def test_a_batch_op_shares_one_call_over_the_units_and_has_a_single_form(tmp_path, plugin_state):
    p = write(tmp_path, "plug_batch.py", BATCH)
    assert sorted(H.load_plugins(["plug_batch"], {"plug_batch": p})) == ["boom", "running_sum"]
    assert "running_sum" in H.BATCH_OPS and "running_sum" in H.OPS
    units = [dict(unit_id=f"u{i}", part=f"p{i}", op="running_sum", args=dict(x=i + 1), arm="a") for i in range(3)]
    written = {}
    done = H.run_batch("running_sum", units, None, put=lambda u, res, arrays: written.setdefault(u["unit_id"], (res, arrays)))
    assert done == ["u0", "u1", "u2"]
    assert [written[u][0]["running"] for u in done] == [1, 3, 6]               # one function saw all the units in order
    assert all(written[u][0]["status"] == "ok" and written[u][0]["op"] == "running_sum" for u in done)
    assert written["u2"][1]["x"].tolist() == [3]
    res, arrays = H.OPS["running_sum"](units[1], None)                          # the one-unit form (local backend)
    assert res == dict(running=2) and arrays["x"].tolist() == [2]


def test_a_batch_op_that_raises_turns_the_rest_into_error_results(tmp_path, plugin_state):
    p = write(tmp_path, "plug_boom.py", BATCH)
    H.load_plugins(["plug_boom"], {"plug_boom": p})
    units = [dict(unit_id=f"b{i}", part=f"p{i}", op="boom", args={}, arm=None) for i in range(3)]
    written = {}
    done = H.run_batch("boom", units, None, put=lambda u, res, arrays: written.setdefault(u["unit_id"], res))
    assert done == ["b0", "b1", "b2"]
    assert written["b0"]["status"] == "ok"
    assert [written[u]["status"] for u in ("b1", "b2")] == ["error", "error"]
    assert "planted" in written["b1"]["error"]
    with pytest.raises(RuntimeError, match="planted"):
        H.run_batch("boom", units, None, raise_errors=True, put=lambda *a: None)


def test_a_batch_op_may_not_emit_a_unit_twice(tmp_path, plugin_state):
    body = ("def twice(units, ctx, emit):\n    emit(units[0], {})\n    emit(units[0], {})\n\n\n"
            "EXP_BATCH_OPS = {'twice': twice}\n")
    p = write(tmp_path, "plug_twice_emit.py", body)
    H.load_plugins(["plug_twice_emit"], {"plug_twice_emit": p})
    units = [dict(unit_id="t0", part="p0", op="twice", args={}, arm=None)]
    written = []
    H.run_batch("twice", units, None, put=lambda u, res, arrays: written.append(res))
    assert len(written) == 1 and written[0]["status"] == "ok"      # the second emit raised: nothing written twice


# ------------------------------------------------------------------------------------------------ the example study
def _demo(tmp_path):
    from interplab.exp.experiment import load_experiment
    return load_experiment(os.path.join(DEMO, "study.json"), raw=str(tmp_path / "raw"), log=lambda *a: None)


def test_surprisal_demo_validates_and_its_op_file_is_sound(tmp_path, plugin_state):
    exp = _demo(tmp_path)
    assert exp.op_files == ("surprisal_ops.py",)
    paths = exp.op_paths()
    assert [os.path.basename(p) for p in paths] == ["surprisal_ops.py"] and os.path.exists(paths[0])
    assert O.plugin_problems(paths) == []
    assert "surprisal" in O.OPS and O.OPS["surprisal"].requires == ("texts",)
    assert [str(p) for p in exp.validate()] == []
    over = exp.host_overrides()
    assert over["exp.op_modules"] == ["surprisal_ops"]


def test_surprisal_demo_units_are_deterministic_and_shuffled(tmp_path, plugin_state):
    exp = _demo(tmp_path)
    units = exp.units()
    again = _demo(tmp_path).units()
    assert units == again
    original = [t for u in units if u["arm"] == "original" for t in u["args"]["texts"]]
    shuffled = [t for u in units if u["arm"] == "shuffled" for t in u["args"]["texts"]]
    assert original == exp.texts() and len(shuffled) == len(original) > 0
    assert all(sorted(s.split()) == sorted(o.split()) for s, o in zip(shuffled, original))     # same words
    assert any(s != o for s, o in zip(shuffled, original))
    assert len({u["unit_id"] for u in units}) == len(units)


def test_the_example_op_loads_on_the_host_from_its_path(plugin_state):
    p = os.path.join(DEMO, "surprisal_ops.py")
    assert H.load_plugins(["surprisal_ops"], {"surprisal_ops": p}) == ["surprisal"]
    assert "surprisal" in H.OPS


# slow
def test_surprisal_demo_smoke_passes_including_pool_local(tmp_path, plugin_state, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    exp = _demo(tmp_path)
    r = exp.smoke(pool_local=True)
    assert r["passed"], r
    assert r["problems"] == [] and r["error"] is None and r["n_units"] > 0
    pl = r["pool_local"]
    assert pl["ok"] and pl["kinds"] == ["surprisal"] and pl["error"] is None
