"""Process-wide defaults. Paths in these YAML files are based at the package checkout."""

import copy
import os
from pathlib import Path

from walllab.config.config_tree import MANIFEST, PROJECT, load_yaml, merge
from walllab.config.config_tree import ROOT as ROOT
from walllab.config.core import HOME, digest, need, read, write


def settings(override=None):
    values = copy.deepcopy(PROJECT["runtime"])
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
PROTOCOLS = PROJECT["protocols"]
PHYSICAL = SETTINGS["physical"]
ANALYSIS = SETTINGS["mechanism"]
PATHS = SETTINGS["paths"]


def location(key):
    return (HOME / PATHS[key]).resolve()


def frozen(run_id):
    """Read the canonical versioned protocol, not a second implementation in Python."""
    need(run_id in PROTOCOLS["files"], f"unknown frozen protocol {run_id}")
    file = PROTOCOLS["files"][run_id]
    locked = MANIFEST[file]
    cfg = copy.deepcopy(PROJECT["frozen"][Path(locked["entry"]).stem])
    need(cfg["run_id"] == run_id and digest(cfg) == locked["sha256"], f"frozen protocol drift: {run_id}")
    return cfg


def record_runtime(directory):
    """Persist effective defaults, including any local changes, for reproducible plans."""
    path = directory / "runtime.resolved.json"
    if path.exists():
        need(digest(read(path)) == digest(SETTINGS), "runtime settings changed, choose new --out")
    else:
        write(path, SETTINGS)
