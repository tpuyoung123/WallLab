"""Process-wide defaults. Paths in these YAML files are based at the package checkout."""

import os
from pathlib import Path

from walllab.config.config_tree import ROOT, expand, load_yaml, merge
from walllab.config.core import HOME, digest, need, read, write

RUNTIME = ROOT / "runtime"


def settings(override=None):
    entry = RUNTIME / "defaults.yaml"
    values = expand(load_yaml(entry), entry.parent, (entry,), ROOT.resolve())
    if override:
        local = load_yaml(Path(override).resolve())

        def check(patch, base, path):
            need(isinstance(patch, dict) and isinstance(base, dict), f"expected mapping at {path}")
            for k, v in patch.items():
                need(k in base, f"unknown setting {path}.{k}")
                if isinstance(base[k], dict):
                    check(v, base[k], path + "." + k)
                else:
                    need(
                        type(v) is type(base[k]) or type(v) in (int, float) and type(base[k]) in (int, float),
                        f"invalid setting type {path}.{k}",
                    )

        check(local, values, "runtime")
        values = merge(values, local)
    return values


SETTINGS = settings(os.environ.get("WALLLAB_SETTINGS"))
PROTOCOLS = load_yaml(RUNTIME / "protocols.yaml")
PHYSICAL = SETTINGS["physical"]
ANALYSIS = SETTINGS["mechanism"]
PATHS = SETTINGS["paths"]


def location(key):
    return (HOME / PATHS[key]).resolve()


def frozen(run_id):
    """Read the canonical versioned protocol, not a second implementation in Python."""
    need(run_id in PROTOCOLS["files"], f"unknown frozen protocol {run_id}")
    file = PROTOCOLS["files"][run_id]
    locked = read(ROOT / PATHS["migration"])[file]
    cfg = load_yaml(ROOT / file)
    need(cfg["run_id"] == run_id and digest(cfg) == locked["sha256"], f"frozen protocol drift: {run_id}")
    return cfg


def record_runtime(directory):
    """Persist effective defaults, including any local changes, for reproducible plans."""
    path = directory / "runtime.resolved.json"
    if path.exists():
        need(digest(read(path)) == digest(SETTINGS), "runtime settings changed, choose new --out")
    else:
        write(path, SETTINGS)
