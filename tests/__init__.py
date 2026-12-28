"""Historical test fixtures are read locally, never fetched during a run."""

import subprocess
import unittest

import yaml

from walllab.config.config_tree import ENTRIES, MANIFEST, ROOT
from walllab.config.core import config, digest, validate_config


def archived_config(path):
    """Only tests for retired protocols may use the pre-cleanup Git snapshot."""
    if path.parent != ROOT or path.is_file() or path.name not in MANIFEST:
        return config(path)
    item = MANIFEST[path.name]
    if (ROOT / item["entry"]).stem in ENTRIES:
        return config(path)
    try:
        raw = subprocess.check_output(
            ["git", "show", f"1b0e8e2cbdf8683d594594985c2632df7a7a6385:configs/{path.name}"],
            cwd=ROOT.parent,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise unittest.SkipTest(f"historical fixture unavailable in shallow checkout: {path.name}") from None
    cfg = validate_config(yaml.safe_load(raw))
    assert digest(cfg) == item["sha256"]
    return cfg
