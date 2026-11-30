"""Run one shell command on a live Lambda session's host through its Jupyter terminal API, and print the output.

  uv run --with websocket-client python -m studygate.infra.jupyter_term <session_dir> '<command>' [seconds]

For diagnosing and unsticking a live host (a model download once sat 18 minutes on an open connection with no
data; `sudo ss -K dst <ip> dport = :443` reset it and the download resumed). The Jupyter user is `ubuntu` with
passwordless sudo; the job runs as root. Read before you act, and never put a credential in a command.
"""
import json
import os
import ssl
import sys
import time
import urllib.parse

from studygate.infra import lambda_session as ls


def ca_bundle(env=None):
    """The certificate bundle named by the usual environment variables, or None for the system's own. A sandbox whose
    proxy re-signs HTTPS traffic sets one of these."""
    env = os.environ if env is None else env
    for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        path = env.get(name)
        if path and os.path.isfile(path):
            return path
    return None


def run(session_dir, cmd, wait=10.0):
    import websocket   # websocket-client, only for this tool (uv run --with websocket-client)
    s = ls.Session(session_dir)
    s.r = json.load(open(s.path))
    j = ls.jupyter(s.find())
    if j is None:
        raise RuntimeError("Jupyter not reachable")
    base, hdr = j
    name = ls.http("POST", base + "/api/terminals", body={}, headers=hdr, timeout=30)["name"]
    u = urllib.parse.urlparse(base)
    url = ("wss" if u.scheme == "https" else "ws") + "://" + u.netloc + u.path.rstrip("/") + f"/terminals/websocket/{name}"
    headers = [f"{k}: {v}" for k, v in hdr.items() if k.lower() in ("authorization", "cookie")]
    sslopt = {"cert_reqs": ssl.CERT_REQUIRED}
    if ca_bundle():
        sslopt["ca_certs"] = ca_bundle()
    ws = websocket.create_connection(url, header=headers, timeout=wait, sslopt=sslopt)
    marker = f"__END_{int(time.time())}__"
    ws.send(json.dumps(["stdin", f"{cmd}; echo {marker}\r"]))
    out, t0 = "", time.time()
    try:
        while time.time() - t0 < wait and out.count(marker) < 2:   # the echoed command, then the real end
            try:
                m = json.loads(ws.recv())
            except Exception:
                break
            if m[0] == "stdout":
                out += m[1]
    finally:
        ws.close()
        try:
            ls.http("DELETE", base + f"/api/terminals/{name}", headers=hdr, timeout=30, raw=True)
        except Exception as e:   # the terminal ends with the host anyway
            print(f"terminal delete: {e}", file=sys.stderr)
    return out


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    print(run(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 10.0)[-8000:])


if __name__ == "__main__":
    main()
