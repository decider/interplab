"""The host terminal tool (interplab/infra/jupyter_term.py) takes its certificate bundle from the environment, never
from a path that exists on one machine only."""
from interplab.infra import jupyter_term as JT


def test_the_certificate_bundle_comes_from_the_usual_variables(tmp_path):
    bundle = tmp_path / "ca.crt"
    bundle.write_text("x")
    assert JT.ca_bundle({}) is None                                           # nothing set: the system's own
    assert JT.ca_bundle({"SSL_CERT_FILE": str(tmp_path / "missing.crt")}) is None
    assert JT.ca_bundle({"REQUESTS_CA_BUNDLE": str(bundle)}) == str(bundle)
    assert JT.ca_bundle({"SSL_CERT_FILE": str(bundle), "REQUESTS_CA_BUNDLE": "/nowhere"}) == str(bundle)


def test_no_file_of_the_kit_names_a_path_of_one_machine():
    import re
    from pathlib import Path
    kit = Path(JT.__file__).resolve().parents[2]
    bad = []
    for path in list((kit / "interplab").rglob("*.py")) + list((kit / "hooks").glob("*.py")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"/root/\.ccr|/home/user/|/tmp/claude", line):
                bad.append(f"{path.relative_to(kit)}:{n}")
    assert not bad, f"a path of one machine: {bad}"
