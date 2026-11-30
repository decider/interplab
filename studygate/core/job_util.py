"""How runner jobs are packed: ``runner.py`` and the stdlib helpers it imports.

A job directory is flat. ``runner.py`` imports the file helpers from ``studygate/host/nm_orders.py``, the one copy of ``atomic_write``, ``atomic_json``,
``sha256_file`` and ``sha256_bytes``; on a host they import it as the flat module ``nm_orders``. So every packager that
copies ``runner.py`` into a job calls :func:`copy_runner`, which copies both. This module itself is not uploaded.
"""
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNNER_FILES = (os.path.join(ROOT, "studygate", "core", "runner.py"),
                os.path.join(ROOT, "studygate", "host", "nm_orders.py"))


def copy_runner(job):
    """Copy ``runner.py`` and ``nm_orders.py`` into the job directory ``job``; returns their paths there."""
    out = []
    for src in RUNNER_FILES:
        shutil.copy(src, job)
        out.append(os.path.join(job, os.path.basename(src)))
    return out
