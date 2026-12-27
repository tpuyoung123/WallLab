"""Shared file layout for the isolated builder and independent audit."""

from pathlib import Path

from walllab.config.core import file_sha, read, write
from walllab.config.settings import SETTINGS
from walllab.protocols.hierarchy import EARLY, ZONES

__all__ = ["read", "write", "file_sha", "EARLY", "ZONES", "D", "V4", "R"]
R = SETTINGS["curriculum"]
D = Path(__file__).resolve().parent
V4 = D.parents[len(Path(R["work"]).parts) - 1] / R["source_manifest"]
