"""WallLab research framework."""

from pathlib import Path

# Old command modules remain discoverable after the canonical packages.
__path__.append(str(Path(__file__).with_name("compat")))


def _register_archived_protocols():
    """Keep old import paths usable without embedding experiment names in Python."""
    import sys

    from walllab.config.settings import PROTOCOLS
    from walllab.protocols import distance, hierarchy, presentation, staged, transfer

    for module in (distance, hierarchy, presentation, staged, transfer):
        key = module.__name__.rsplit(".", 1)[1]
        alias = PROTOCOLS["legacy_modules"][key]
        sys.modules[f"{__name__}.{alias}"] = module
        globals()[alias] = module


_register_archived_protocols()
