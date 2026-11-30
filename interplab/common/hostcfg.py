"""The host config for a run: ``interplab/config/host_config.json`` plus a caller's host modules and overrides.

The host config is one JSON file of named entries (``interplab/host/nm_config.py`` loads, checks and hashes it). The
sandbox writes the effective config into the job folder, and every order carries its hash, so the GPU host refuses
an order made for another config.
"""
import os

from interplab.common.design import is_test

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOST_CONFIG = os.path.join(ROOT, "interplab", "config", "host_config.json")


def build_cfg(host_modules, overrides=None, extra=None, *, test=None, tiny_model=True, config=HOST_CONFIG):
    """``nm_config.load(config)`` with, in this order: ``host_modules`` added to ``job.handler_modules`` (new ones
    only, order kept), ``overrides``, then under test (with ``tiny_model``) ``model.run = model.tiny``, then
    ``extra``. ``test`` None means :func:`interplab.common.design.is_test` (``INTERPLAB_TEST=1``)."""
    from interplab.host import nm_config
    test = is_test() if test is None else test
    mods = list(nm_config.load(config, test=test)["job.handler_modules"])
    o = {"job.handler_modules": mods + [m for m in host_modules if m not in mods]}
    o.update(overrides or {})
    if test and tiny_model:
        o["model.run"] = "model.tiny"
    o.update(extra or {})
    return nm_config.load(config, test=test, overrides=o)
