"""The shared GPU board: which GPUs each session holds, which launches are in flight, which warm hosts are on offer.

Several agent sessions can run in separate containers and share one Lambda account (at most the user's
limit on GPU instances, ``max_gpu_instances``). Each session's own queue and warm registry are on its own disk,
so two sessions could race for the last GPU, and a warm GPU one session holds was invisible to the others. The board
fixes both.

**The board is data, never approval.** Reading an offer or a claim gives no right to spend. Taking a GPU is new
spending: it needs the taker's own approval and its own ledger reservation. A claim
only keeps the count honest; it does not start, pay for or approve anything.

Storage: an orphan git branch ``gpu-board`` (``INTERPLAB_GPU_BOARD_BRANCH``) of a remote every session can already push
to. One file per session, ``board/<session>.json``, so two sessions never write the same file. Git keeps the history.
No credentials, IP addresses, Jupyter links or tokens are ever written (``check_public`` refuses them).

It is **off by default**: the user turns it on by setting ``INTERPLAB_GPU_BOARD`` to anything but an off word. The
session slug comes from the cloud container's session id (``auto_session``). Settings (read at call time, so no
restart is needed)::

    INTERPLAB_GPU_BOARD=origin                 # on, with this checkout's ``origin`` remote as the board
    INTERPLAB_GPU_BOARD=<git URL or path>      # on, with another board (tests, drills)
    INTERPLAB_GPU_BOARD=off                    # off (``--no-board`` does the same for one command)
    INTERPLAB_GPU_BOARD_SESSION=<slug>         # a fixed slug instead of the automatic one

Under ``INTERPLAB_TEST=1`` the board stays off unless ``INTERPLAB_GPU_BOARD`` names one, so a test never reaches origin.

Count rule before a launch: live Lambda instances (the real source, ``gpu_transport.live_instance_count``) plus the
board's unexpired "launching" claims that are not yet on Lambda. The launch is refused if that would pass the user's
limit (``max_gpu_instances``). The count and the claim are one step: the claim is pushed on top of the exact board
state it counted, so two sessions racing for the last slot cannot both win (the second push is refused, re-reads the board and sees the first claim).

  python -m interplab.infra.gpu_board status | claim | release | offer | take | serve | receipt   (``--help`` on each)

Hand-offs of warm hosts are in ``gpu_handoff.py``; the state fields below are shared with it.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid

from interplab.common import io as cio
from interplab.common import paid
from interplab.infra import gpu_transport as GT

ENV_BOARD = "INTERPLAB_GPU_BOARD"
ENV_SESSION = "INTERPLAB_GPU_BOARD_SESSION"
ENV_DIR = "INTERPLAB_GPU_BOARD_DIR"
ENV_BRANCH = "INTERPLAB_GPU_BOARD_BRANCH"
SCHEMA = "gpu_board_v1"
BRANCH = "gpu-board"
MAX_INSTANCES = GT.MAX_INSTANCES
CLAIM_TTL_S = 300.0          # a launch claim covers the POST and the gap until the instance is listed
INSTANCE_TTL_PAD_S = 600.0   # an instance entry outlives its deadline by this much
TAKE_TTL_S = 900.0
KEEP_DONE_S = 3600.0         # finished offers, takes and released rows stay in the file this long
PUSH_TRIES = 4
BACKOFF_S = (0.5, 1.0, 2.0, 4.0)
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_BAD_KEY_RE = re.compile(r"token|secret|password|passphrase|credential|jupyter|ssh|api_?key", re.I)


class BoardError(RuntimeError):
    """The board could not be read or written (no remote, push lost four times, bad slug)."""


class BoardRefused(GT.InstanceLimit):
    """A launch claim was refused: the account would pass the instance limit. Nothing was claimed."""


def check_public(obj, path="doc"):
    """Raise ValueError when ``obj`` holds anything that looks like a credential, an IP address or a link."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _BAD_KEY_RE.search(str(k)):
                raise ValueError(f"{path}.{k}: a key like this must never be on the board")
            check_public(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_public(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        if "://" in obj or _IP_RE.search(obj):
            raise ValueError(f"{path}: a link or an IP address must never be on the board")


def new_id(prefix=""):
    return prefix + uuid.uuid4().hex[:12]


OFF_WORDS = ("off", "0", "false", "no", "none")
ENV_REMOTE_SESSION = "CLAUDE_CODE_REMOTE_SESSION_ID"     # set by the cloud container; the same after a restart or resume


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def origin_url():
    """This checkout's ``origin`` URL, or None (no git, no origin remote)."""
    try:
        out = subprocess.run(["git", "-C", _repo_root(), "remote", "get-url", "origin"], capture_output=True, text=True,
                             timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def explicitly_off(env=None):
    """True when ``INTERPLAB_GPU_BOARD`` is set to an off word (``off``, ``0``, ``false``, ``no``, ``none``). The CLI flags
    ``--no-board`` set it for their own process."""
    env = os.environ if env is None else env
    return str(env.get(ENV_BOARD, "")).strip().lower() in OFF_WORDS


def enabled(env=None):
    """Is the board on? **Off by default.** It is for several agent sessions that share one cloud account, and it
    writes to a branch of the project's git remote, so the user turns it on: ``INTERPLAB_GPU_BOARD`` set to anything
    but an off word. Read at call time, so a long-running session picks up a change without a restart."""
    env = os.environ if env is None else env
    if explicitly_off(env):
        return False
    return bool(str(env.get(ENV_BOARD, "")).strip())


def _git_common_dir():
    out = subprocess.run(["git", "-C", _repo_root(), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                         capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def auto_session(env=None):
    """This session's board slug when ``INTERPLAB_GPU_BOARD_SESSION`` is not set. In order: the cloud container's session
    id (hashed to ``cc-<10 hex>``: stable across restarts and resumes, the same in every worktree and subagent of the
    session), else an id stored once in the repository's git directory (shared by all worktrees of this clone, never
    committed), else one under the ignored ``runs/`` directory."""
    env = os.environ if env is None else env
    rid = str(env.get(ENV_REMOTE_SESSION) or "").strip()
    if rid:
        return "cc-" + hashlib.sha256(rid.encode()).hexdigest()[:10]
    common = _git_common_dir()
    path = os.path.join(common, "gpu_board_session") if common else os.path.join(_repo_root(), "runs", "gpu_board", "session_id")
    try:
        with open(path) as fh:
            slug = fh.read().strip()
        if SLUG_RE.match(slug):
            return slug
    except OSError:
        pass
    slug = "cc-" + uuid.uuid4().hex[:10]
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            fh.write(slug + "\n")
        os.replace(tmp, path)
        with open(path) as fh:         # two processes starting together: the file that won is the id
            slug = fh.read().strip() or slug
    except OSError:
        pass
    return slug


def from_env(env=None, **kw):
    """The board this process is configured for, or None (off: callers do nothing). ``INTERPLAB_GPU_BOARD`` names the
    remote (``origin``: this checkout's origin); the slug is ``INTERPLAB_GPU_BOARD_SESSION`` or ``auto_session``."""
    env = os.environ if env is None else env
    if not enabled(env):
        return None
    remote = str(env.get(ENV_BOARD, "")).strip() or "origin"
    if remote.lower() in ("1", "on", "true", "yes"):      # an "on" word means this checkout's origin
        remote = "origin"
    session = env.get(ENV_SESSION) or auto_session(env)
    if remote == "origin":
        remote = origin_url()
        if not remote:
            raise BoardError("the board uses origin but this checkout has no origin remote")
    work = env.get(ENV_DIR) or os.path.join(_repo_root(), "runs", "gpu_board",
                                            hashlib.sha256(remote.encode()).hexdigest()[:10])
    return Board(remote, session, work, branch=env.get(ENV_BRANCH) or BRANCH, **kw)


def lambda_rows():
    """The account's instances now (read-only; needs LAMBDA_CLOUD_API)."""
    from interplab.infra.lambda_session import api
    return api("GET", "/instances")["data"]


def _live(rows):
    return [r for r in rows if r.get("status") != "terminated"]


class Board:
    """A local clone of the board branch plus the write loop. ``remote``: a git URL or path; ``session``: this
    session's slug; ``work``: the clone directory; ``now``/``sleep`` are replaced in tests."""

    def __init__(self, remote, session, work, *, branch=BRANCH, now=time.time, sleep=time.sleep, tries=PUSH_TRIES,
                 backoff_s=BACKOFF_S, git="git", log=print):
        if not SLUG_RE.match(session or ""):
            raise BoardError(f"bad session slug {session!r}: use 1-40 characters of a-z, 0-9, _ or -")
        self.remote, self.session, self.work, self.branch = remote, session, os.path.abspath(work), branch
        self.now, self.sleep, self.tries, self.backoff_s, self.git, self.log = now, sleep, int(tries), backoff_s, git, log
        self.pushes = 0          # successful pushes by this object (tests read it)
        self.conflicts = 0       # pushes refused because the board moved (tests read it)
        self._lock_depth = 0
        self._lock_owner = None  # thread holding the clone lock (re-entry is per thread)
        self._thread_lock = threading.Lock()

    # ------------------------------------------------------------------------------------------------ git plumbing
    def _run(self, *args, check=True):
        env = dict(os.environ, GIT_AUTHOR_NAME=f"gpu-board-{self.session}", GIT_AUTHOR_EMAIL="gpu-board@invalid",
                   GIT_COMMITTER_NAME=f"gpu-board-{self.session}", GIT_COMMITTER_EMAIL="gpu-board@invalid",
                   GIT_TERMINAL_PROMPT="0")
        p = subprocess.run([self.git, "-c", "commit.gpgsign=false", "-c", "gc.auto=0", *args], cwd=self.work, env=env,
                           capture_output=True, text=True)
        if check and p.returncode:
            raise BoardError(f"git {' '.join(args[:2])} failed: {(p.stderr or p.stdout).strip()[:300]}")
        return p

    @contextlib.contextmanager
    def _locked(self):
        """One process at a time in this clone (re-entrant). A session's main process and its detached watcher share
        one clone; a read's ``reset --hard`` between another process's commit and push silently dropped that update."""
        me = threading.get_ident()
        if self._lock_depth and self._lock_owner == me:
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
            return
        os.makedirs(os.path.dirname(self.work), exist_ok=True)
        with self._thread_lock, open(self.work + ".lock", "a") as fh:  # other threads of this object, then other processes
            fcntl.flock(fh, fcntl.LOCK_EX)
            self._lock_owner, self._lock_depth = me, 1
            try:
                yield
            finally:
                self._lock_owner, self._lock_depth = None, 0
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _ensure_clone(self):
        os.makedirs(self.work, exist_ok=True)
        if not os.path.isdir(os.path.join(self.work, ".git")):
            self._run("init", "-q", "-b", self.branch)
            self._run("remote", "add", "origin", self.remote)
        else:
            self._run("remote", "set-url", "origin", self.remote)

    def sync(self):
        """Make the local clone equal to the remote board branch (empty when the branch does not exist yet)."""
        self._ensure_clone()
        p = self._run("fetch", "-q", "--depth", "1", "origin", f"+refs/heads/{self.branch}:refs/remotes/origin/{self.branch}",
                      check=False)
        if p.returncode == 0:
            self._run("reset", "-q", "--hard", f"origin/{self.branch}")
            self._run("clean", "-q", "-fd")
            return True
        if "couldn't find remote ref" not in (p.stderr or "") and "not found" not in (p.stderr or "").lower():
            raise BoardError(f"cannot fetch the board: {(p.stderr or '').strip()[:300]}")
        # No branch yet: start empty; the first push creates it.
        self._run("update-ref", "-d", f"refs/heads/{self.branch}", check=False)
        self._run("read-tree", "--empty")
        board = os.path.join(self.work, "board")
        if os.path.isdir(board):
            for f in os.listdir(board):
                os.remove(os.path.join(board, f))
        return False

    def _docs(self):
        out, d = {}, os.path.join(self.work, "board")
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".json"):
                    doc = cio.read_json(os.path.join(d, f), None, missing_ok=True)
                    if isinstance(doc, dict):
                        out[f[:-5]] = doc
        return out

    def _empty(self):
        return dict(schema=SCHEMA, session=self.session, updated_at=self.now(), claims=[], instances=[], offers=[], takes=[])

    def _prune(self, doc):
        t = self.now()
        doc["claims"] = [c for c in doc["claims"] if float(c["expires_at"]) > t]
        doc["instances"] = [i for i in doc["instances"] if float(i["expires_at"]) > t - KEEP_DONE_S]
        done = ("handed_off", "expired", "withdrawn", "failed")
        doc["offers"] = [o for o in doc["offers"] if not (o["state"] in done and float(o.get("closed_at") or t) < t - KEEP_DONE_S)]
        doc["takes"] = [k for k in doc["takes"] if float(k["expires_at"]) > t - KEEP_DONE_S]
        return doc

    def update(self, mutate, message):
        """The one write path. Up to ``tries`` times: fetch, hand ``mutate(own_doc, others)`` the board as it is now,
        write only this session's file, commit, push without force. A refused push (the board moved) or a network
        error waits (0.5, 1, 2, 4 s) and starts over from a fresh fetch, so ``mutate`` always decides on the state its
        push lands on. ``mutate`` may raise (nothing is written) or return a value, which is returned. Writes nothing
        and pushes nothing when the file would not change."""
        last = None
        for attempt in range(self.tries):
            try:
                with self._locked():
                    self.sync()
                    docs = self._docs()
                    own = docs.pop(self.session, None) or self._empty()
                    own.setdefault("claims", [])
                    result = mutate(own, docs)
                    own["updated_at"] = self.now()
                    own["session"] = self.session
                    self._prune(own)
                    check_public(own)
                    path = os.path.join(self.work, "board", f"{self.session}.json")
                    before = cio.read_json(path, None, missing_ok=True)
                    if before is not None and {k: v for k, v in before.items() if k != "updated_at"} == \
                            {k: v for k, v in own.items() if k != "updated_at"}:
                        return result
                    cio.write_json(path, own)
                    self._run("add", "--", f"board/{self.session}.json")
                    self._run("commit", "-q", "-m", f"{self.session}: {message}"[:200])
                    p = self._run("push", "-q", "origin", f"HEAD:refs/heads/{self.branch}", check=False)
                    if p.returncode == 0:
                        self.pushes += 1
                        return result
                    self.conflicts += 1
                    last = (p.stderr or p.stdout or "").strip()[:200]
            except BoardError as e:
                last = str(e)
            if attempt < self.tries - 1:
                self.sleep(self.backoff_s[min(attempt, len(self.backoff_s) - 1)])
        raise BoardError(f"could not push the board after {self.tries} tries ({last})")

    # ------------------------------------------------------------------------------------------------ reading
    def read(self, include_expired=False):
        """The board now (fetched): ``sessions`` (slug -> file), and flat lists ``claims``, ``instances``, ``offers``,
        ``takes``, each row carrying its ``session``. Expired claims and offers are dropped unless asked for."""
        with self._locked():
            self.sync()
            sessions = self._docs()
        t = self.now()
        out = dict(schema=SCHEMA, now=t, sessions=sessions, claims=[], instances=[], offers=[], takes=[])
        for slug, doc in out["sessions"].items():
            for kind in ("claims", "instances", "offers", "takes"):
                for row in doc.get(kind) or []:
                    live = float(row.get("expires_at") or 0) > t
                    if kind == "instances":
                        live = True      # informational; it is dropped on release, never by the clock alone
                    if include_expired or live:
                        out[kind].append(dict(row, session=slug))
        return out

    def count(self, rows=None, board=None):
        """``dict(live, claims, total)``: live Lambda instances plus unexpired launch claims that Lambda does not show
        yet. ``rows``: the account's instances (a list or a callable), default the Lambda API."""
        rows = rows() if callable(rows) else rows
        rows = lambda_rows() if rows is None else rows
        return self._count(rows, board or self.read())

    @staticmethod
    def _count(rows, board):
        if isinstance(rows, int):      # a bare count (tests, ``gpu_transport`` hooks): claims cannot be matched by name
            claims = [c for c in board["claims"] if not c.get("instance_id")]
            return dict(live=rows, claims=len(claims), total=rows + len(claims), claim_ids=[c["claim_id"] for c in claims])
        live = _live(rows)
        names = {r.get("name") for r in live if r.get("name")}
        ids = {r.get("id") for r in live}
        claims = [c for c in board["claims"] if not (c.get("launch_name") in names or c.get("instance_id") in ids)]
        return dict(live=len(live), claims=len(claims), total=len(live) + len(claims), claim_ids=[c["claim_id"] for c in claims])

    def foreign_claims(self):
        """Unexpired launch claims by other sessions (what ``gpu_transport.live_instance_count`` adds)."""
        return sum(1 for c in self.read()["claims"] if c["session"] != self.session)

    # ------------------------------------------------------------------------------------------------ launches
    def claim_launch(self, step, gpu_type=None, *, ttl_s=CLAIM_TTL_S, rows=None, limit=MAX_INSTANCES, launch_name=None,
                     note=""):
        """Claim one slot for a launch about to be posted. Counts live Lambda instances (``rows``: a list, an int or a
        callable; default the Lambda API) plus the board's unmatched claims and refuses (``BoardRefused``) if that plus
        one passes ``limit``. The count and the push are one step, so racing sessions cannot both take the last slot.
        Returns the claim (``claim_id`` ...); call ``record_instance`` once the instance exists, or ``release``."""
        got = rows() if callable(rows) else rows
        got = lambda_rows() if got is None else got
        claim = dict(claim_id=new_id("c"), step=str(step), gpu_type=gpu_type, created_at=self.now(),
                     expires_at=self.now() + float(ttl_s), launch_name=launch_name, note=str(note)[:200])

        def mutate(own, others):
            t = self.now()
            board = dict(claims=[dict(c, session=self.session) for c in own["claims"] if float(c["expires_at"]) > t] +
                         [dict(c, session=s) for s, d in others.items() for c in d.get("claims") or []
                          if float(c["expires_at"]) > t])
            n = self._count(got, board)
            if n["total"] + 1 > limit:
                raise BoardRefused(f"{n['live']} GPU instances are live and {n['claims']} launches are claimed on the "
                                   f"board (limit {limit}, the user's limit on GPU instances); nothing launched")
            own["claims"].append(claim)
            return claim

        return self.update(mutate, f"claim {claim['claim_id']} for {step}")

    def record_instance(self, claim_id, instance_id, *, step=None, gpu_type=None, deadline_unix=None, hourly_usd=None,
                        note="", via=None):
        """The launch worked: the claim becomes an instance entry (``claim_id`` may be None for a re-attached or taken
        instance). ``deadline_unix`` is the host's hard deadline; the entry expires ``INSTANCE_TTL_PAD_S`` after it."""
        def mutate(own, others):
            old = next((c for c in own["claims"] if c["claim_id"] == claim_id), None)
            own["claims"] = [c for c in own["claims"] if c["claim_id"] != claim_id]
            own["instances"] = [i for i in own["instances"] if i["instance_id"] != instance_id]
            dl = float(deadline_unix) if deadline_unix else self.now() + 6 * 3600
            row = dict(instance_id=instance_id, step=step or (old or {}).get("step"), gpu_type=gpu_type or (old or {}).get("gpu_type"),
                       deadline_unix=dl, hourly_usd=hourly_usd, recorded_at=self.now(), expires_at=dl + INSTANCE_TTL_PAD_S,
                       claim_id=claim_id, note=str(note)[:200], via=via)
            own["instances"].append(row)
            return row

        return self.update(mutate, f"instance {instance_id}")

    def release(self, claim_id=None, instance_id=None, why="released"):
        """Drop a claim and/or an instance entry (and any offer of that instance). Returns what was removed."""
        def mutate(own, others):
            n = len(own["claims"]) + len(own["instances"]) + len(own["offers"])
            own["claims"] = [c for c in own["claims"] if claim_id is None or c["claim_id"] != claim_id]
            own["instances"] = [i for i in own["instances"] if instance_id is None or i["instance_id"] != instance_id]
            for o in own["offers"]:
                if instance_id is not None and o["instance_id"] == instance_id and o["state"] in ("offered", "granted"):
                    o.update(state="withdrawn", closed_at=self.now(), why=why)
            return n - (len(own["claims"]) + len(own["instances"]) + len(own["offers"]))

        return self.update(mutate, f"release {claim_id or instance_id}")

    # ------------------------------------------------------------------------------------------------ offers, takes
    def offers(self, fingerprint=None, instance_id=None, states=("offered",), include_expired=False):
        """Other sessions' offers (and this one's), newest first; ``fingerprint`` keeps only matching ones."""
        rows = [o for o in self.read(include_expired)["offers"] if o["state"] in states]
        if fingerprint is not None:
            rows = [o for o in rows if o["fingerprint"] == fingerprint]
        if instance_id is not None:
            rows = [o for o in rows if o["instance_id"] == instance_id]
        return sorted(rows, key=lambda o: -float(o.get("posted_at") or 0))

    def post_offer(self, offer):
        """Add (or replace by ``offer_id``) this session's offer; ``offer`` is built by ``gpu_handoff``."""
        def mutate(own, others):
            own["offers"] = [o for o in own["offers"] if o["offer_id"] != offer["offer_id"]]
            own["offers"].append(dict(offer))
            return offer

        return self.update(mutate, f"offer {offer['offer_id']}")

    def update_offer(self, offer_id, only_from=None, **fields):
        """Change fields of one of this session's offers; ``only_from``: states it may be in (else nothing changes).
        Returns the offer after the change, or None."""
        def mutate(own, others):
            o = next((o for o in own["offers"] if o["offer_id"] == offer_id), None)
            if o is None or (only_from is not None and o["state"] not in only_from):
                return None
            o.update(fields)
            return dict(o)

        return self.update(mutate, f"offer {offer_id} -> {fields.get('state', 'update')}")

    def put_take(self, offer_id, **fields):
        """Create or change this session's take of ``offer_id`` (its claim, then ``attached`` once its own controller
        and watchdog watch the host)."""
        def mutate(own, others):
            k = next((k for k in own["takes"] if k["offer_id"] == offer_id), None)
            if k is None:
                k = dict(offer_id=offer_id, state="claimed", claimed_at=self.now(), expires_at=self.now() + TAKE_TTL_S)
                own["takes"].append(k)
            k.update(fields)
            return dict(k)

        return self.update(mutate, f"take {offer_id} -> {fields.get('state', 'claimed')}")

    def takes_of(self, offer_id):
        return [k for k in self.read(include_expired=True)["takes"] if k["offer_id"] == offer_id]

    # ------------------------------------------------------------------------------------------------ text
    def status_text(self, rows=None):
        b = self.read()
        try:
            n = self.count(rows, b)
        except Exception as e:   # noqa: BLE001  the board is still worth printing without a Lambda key
            n = dict(live="?", claims=len(b["claims"]), total="?")
            print(f"(Lambda count unavailable: {type(e).__name__})", file=sys.stderr)
        t = b["now"]
        out = [f"board {self.branch} on {self.session}: live {n['live']}, unmatched claims {n['claims']}, "
               f"total {n['total']} of {MAX_INSTANCES}"]
        for slug, doc in sorted(b["sessions"].items()):
            out.append(f"  {slug}: updated {int(t - float(doc.get('updated_at') or 0))} s ago")
        for c in b["claims"]:
            out.append(f"  claim {c['claim_id']} ({c['session']}, {c['step']}, {c.get('gpu_type')}): "
                       f"{max(0, int(float(c['expires_at']) - t))} s left")
        for i in b["instances"]:
            out.append(f"  instance {i['instance_id']} ({i['session']}, {i.get('step')}, {i.get('gpu_type')}): "
                       f"deadline in {int((float(i['deadline_unix']) - t) / 60)} min")
        for o in b["offers"]:
            out.append(f"  offer {o['offer_id']} ({o['session']}, {o['state']}): instance {o['instance_id']}, "
                       f"{o.get('gpu_type')}, model {o.get('model')}, warm {max(0, int((float(o['warm_until']) - t) / 60))} min, "
                       f"fingerprint {o['fingerprint'][:10]}")
        for k in b["takes"]:
            out.append(f"  take {k['offer_id']} by {k['session']}: {k['state']}")
        return out


# ---------------------------------------------------------------------------------------------------- call-site helpers
def board_or_none(env=None, **kw):
    """The configured board, or None when it is off or cannot be built (never raises: the board must not stop a
    launch that the old rules allow, except through a refused claim)."""
    try:
        return from_env(env, **kw)
    except BoardError as e:
        print(f"gpu board: not used ({e})", file=sys.stderr)
        return None


def finish_launch(board, claim, receipt, *, step=None, deadline_unix=None, hourly_usd=None):
    """After a launch POST: turn the claim into an instance entry if the receipt has the instance id, release it if the
    launch is certainly not pending, else leave it to expire (the instance may still appear). Never raises."""
    try:
        if receipt.get("instance_id"):
            board.record_instance(claim["claim_id"], receipt["instance_id"], step=step, gpu_type=receipt.get("type"),
                                  deadline_unix=deadline_unix or receipt.get("deadline_unix"),
                                  hourly_usd=hourly_usd or receipt.get("hourly_usd"))
        elif not any(receipt.get(k) for k in ("launch_pending", "launch_unknown", "launch_reserved")):
            board.release(claim_id=claim["claim_id"], why="launch did not happen")
    except Exception as e:   # noqa: BLE001
        print(f"gpu board: could not update the claim ({type(e).__name__}); it expires by itself", file=sys.stderr)


# ---------------------------------------------------------------------------------------------------- command line
def _board(a):
    if getattr(a, "no_board", False):
        raise SystemExit("--no-board: the board is off for this command")
    b = from_env()
    if b is None:
        raise SystemExit(f"{ENV_BOARD} is not set or is off (set it to a git URL, a path, or 'origin')")
    return b


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m interplab.infra.gpu_board", description=(
        "The shared GPU board. Data, never approval: a claim or an offer gives no right to spend. Taking a GPU is "
        "new spending and needs your own approval and ledger reservation."))
    ap.add_argument("--no-board", action="store_true", help="refuse to touch the board (behavior as without it)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="live instances, claims, instances and offers on the board")
    s.add_argument("--json", action="store_true")
    s.add_argument("--no-lambda", action="store_true", help="do not read Lambda (no key needed)")
    c = sub.add_parser("claim", help="claim one launch slot (refused when max_gpu_instances would be passed)")
    c.add_argument("--step", required=True)
    c.add_argument("--gpu-type")
    c.add_argument("--ttl-s", type=float, default=CLAIM_TTL_S)
    r = sub.add_parser("release", help="drop a claim or an instance entry (and withdraw its offer)")
    r.add_argument("--claim")
    r.add_argument("--instance")
    o = sub.add_parser("offer", help="offer a warm shared host (a --shared-host dir) to other sessions")
    o.add_argument("--dir", required=True, help="the warm host's directory")
    o.add_argument("--step", default=None)
    o.add_argument("--serve", action="store_true", help="then watch the offer until it is taken or expires")
    t = sub.add_parser("take", help="take an offered warm host: needs your own approval and reservation")
    t.add_argument("--offer", required=True)
    t.add_argument("--dir", required=True, help="where this session keeps the host's record (a new directory)")
    t.add_argument("--reserved-usd", type=float, required=True, help="YOUR ledger reservation for the hold and the studies")
    t.add_argument("--step", required=True)
    t.add_argument("--wait-s", type=float, default=180.0)
    t.add_argument("--host-file", action="append", default=[], metavar="PATH",
                   help="a study's handler module to put on the host besides the standard host files")
    t.add_argument("--exact", action="store_true", help="take only a host whose code fingerprint equals this checkout's")
    paid.add_flag(t)
    sv = sub.add_parser("serve", help="the offering session's watcher: grants, hands over, expires (one pass with --once)")
    sv.add_argument("--dir", required=True)
    sv.add_argument("--once", action="store_true")
    sv.add_argument("--poll-s", type=float, default=10.0)
    sv.add_argument("--max-s", type=float, default=None, help="stop watching after this many seconds (the warm window)")
    rc = sub.add_parser("receipt", help="the receipt lines of a handed-over host: this session's share")
    rc.add_argument("--dir", required=True)
    rc.add_argument("--offer", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "take":
        paid.require(getattr(a, "experimental", False))     # first: before the board is read, a claim made or a host reached
    b = _board(a)
    if a.cmd == "status":
        if a.json:
            print(json.dumps(b.read(), indent=1, sort_keys=True))
        else:
            print("\n".join(b.status_text(rows=[] if a.no_lambda else None)))
    elif a.cmd == "claim":
        print(json.dumps(b.claim_launch(a.step, a.gpu_type, ttl_s=a.ttl_s), indent=1))
    elif a.cmd == "release":
        if not (a.claim or a.instance):
            raise SystemExit("give --claim or --instance")
        print(json.dumps(dict(removed=b.release(a.claim, a.instance))))
    else:
        from interplab.infra import gpu_handoff as H
        if a.cmd == "offer":
            print(json.dumps(H.offer_host(b, a.dir, step=a.step), indent=1, sort_keys=True))
            if a.serve:
                H.serve(b, a.dir)
        elif a.cmd == "take":
            from interplab.infra import shared_host as SH
            files = SH.host_job_files() + list(a.host_file)
            print(json.dumps(H.take(b, a.offer, a.dir, reserved_usd=a.reserved_usd, step=a.step, wait_s=a.wait_s,
                                    identity=H.local_identity(files=files), files=files, wide=not a.exact),
                             indent=1, sort_keys=True))
        elif a.cmd == "serve":
            if a.once:
                print(json.dumps(H.serve_once(b, a.dir), indent=1, sort_keys=True, default=str))
            else:
                H.serve(b, a.dir, poll_s=a.poll_s, max_s=a.max_s)
        elif a.cmd == "receipt":
            print(json.dumps(H.receipt_lines(b, a.dir, a.offer), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
