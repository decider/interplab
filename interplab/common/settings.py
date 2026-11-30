"""The user's project settings: what one person decides once for the whole project.

They live in ``settings.json`` at the kit root (a small JSON object, committed with the project so every session
reads the same rules). An environment variable wins over the file; a safe default applies when neither is set.

    name                 environment variable          default   meaning
    max_gpu_instances    INTERPLAB_MAX_INSTANCES        2         the most GPU instances on the cloud account at once,
                                                                  every session counted; a launch past it is refused
    hf_dataset           INTERPLAB_HF_DATASET           ""        the private dataset results are uploaded to, "user/name";
                                                                  empty: results stay on this disk
    hf_prefix            INTERPLAB_HF_PREFIX            "studies" the folder inside that dataset this project uploads
                                                                  under (a study's files land in <hf_prefix>/<study id>),
                                                                  so several projects can share one dataset
    lambda_ssh_key       INTERPLAB_LAMBDA_SSH_KEY       ""        the name of the SSH key on the GPU provider's account
                                                                  that a launch request carries; empty: the account's
                                                                  only key

The shared GPU board (several sessions on one cloud account) is not a setting here: it is off unless the
environment variable ``INTERPLAB_GPU_BOARD`` turns it on (``docs/GPU.md``).

``python -m interplab.doctor`` prints the values in force. Standard library only.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULTS = {"max_gpu_instances": 2, "hf_dataset": "", "hf_prefix": "studies", "lambda_ssh_key": ""}
ENV = {"max_gpu_instances": "INTERPLAB_MAX_INSTANCES", "hf_dataset": "INTERPLAB_HF_DATASET",
       "hf_prefix": "INTERPLAB_HF_PREFIX", "lambda_ssh_key": "INTERPLAB_LAMBDA_SSH_KEY"}
HARD_MAX_INSTANCES = 16     # a typing slip must not turn into a fleet: more than this is refused outright


def path():
    return os.environ.get("INTERPLAB_SETTINGS") or os.path.join(ROOT, "settings.json")


def load():
    """The settings file as a dict ({} when there is none). A file that is not a JSON object is an error."""
    p = path()
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"{p} must hold one JSON object")
    unknown = sorted(set(doc) - set(DEFAULTS) - {"about"})
    if unknown:
        raise ValueError(f"{p} has unknown settings {unknown}; known: {sorted(DEFAULTS)}")
    return doc


def get(name, env=None):
    """The value in force: the environment variable, else the file, else the default."""
    env = os.environ if env is None else env
    v = env.get(ENV[name])
    if v is not None and str(v).strip() != "":
        return v
    doc = load()
    return doc[name] if name in doc and doc[name] is not None else DEFAULTS[name]


def source(name, env=None):
    """Where the value in force comes from: 'environment', 'settings.json' or 'default'."""
    env = os.environ if env is None else env
    v = env.get(ENV[name])
    if v is not None and str(v).strip() != "":
        return "environment"
    return "settings.json" if name in load() else "default"


def max_gpu_instances(env=None):
    n = int(get("max_gpu_instances", env))
    if not 1 <= n <= HARD_MAX_INSTANCES:
        raise ValueError(f"max_gpu_instances must be 1..{HARD_MAX_INSTANCES}, got {n}")
    return n


def hf_dataset(env=None):
    return str(get("hf_dataset", env) or "").strip()


def hf_prefix(env=None):
    """The folder inside the dataset that this project uploads under: plain path parts, no leading or trailing slash."""
    p = str(get("hf_prefix", env) or "").strip().strip("/")
    parts = p.split("/") if p else []
    if not parts or any(not part or part in (".", "..") or part.startswith(".") for part in parts):
        raise ValueError(f"hf_prefix must be a plain folder path such as 'studies' or 'project-a/studies', got {p!r}")
    return p


def lambda_ssh_key(env=None):
    return str(get("lambda_ssh_key", env) or "").strip()
