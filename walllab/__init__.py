"""WallLab research framework."""

from pathlib import Path

# Old command modules remain discoverable after the canonical packages.
__path__.append(str(Path(__file__).with_name("compat")))


def _register_archived_protocols():
    """Keep old import paths usable without embedding experiment names in Python."""
    import sys

    from walllab.analysis import analysis_config
    from walllab.config import config_tree, core
    from walllab.config.settings import PROTOCOLS
    from walllab.data import cohort
    from walllab.evaluation import plan, score
    from walllab.inference import backend
    from walllab.protocols import distance, hierarchy, presentation, staged, transfer
    from walllab.tools import utilities

    for module in (
        distance,
        hierarchy,
        presentation,
        staged,
        transfer,
        core,
        config_tree,
        cohort,
        plan,
        score,
        backend,
        analysis_config,
        utilities,
    ):
        key = module.__name__.rsplit(".", 1)[1]
        alias = PROTOCOLS["legacy_modules"].get(key, key)
        sys.modules[f"{__name__}.{alias}"] = module
        globals()[alias] = module


_register_archived_protocols()
