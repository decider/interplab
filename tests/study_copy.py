"""Copy an example study for a test without the run data a user's own demo run left in the folder.

The README tells a new user to run the demo study and then the tests. That run leaves a lock, results, receipts and a
smoke receipt in ``studies/exp_demo``; a test that copied them would start on top of a test run and be refused."""
import shutil

RUN_DATA = ("lock.json", "smoke_receipt.json", "results", "receipts", "RESULTS.md", "__pycache__", "*.json.lock")


def copy_study(src, dst, *extra_ignore):
    """Copy the study folder ``src`` to ``dst``, leaving out run data (and any ``extra_ignore`` patterns)."""
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*RUN_DATA, *extra_ignore))
    return dst
