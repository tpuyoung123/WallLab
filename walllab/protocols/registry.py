"""Select a compiler by the frozen protocol manifest, never by a run name prefix."""

from walllab.config.settings import PROTOCOLS
from walllab.protocols.distance import compile_distance
from walllab.protocols.hierarchy import compile_layers, validate
from walllab.protocols.presentation import compile_presentation
from walllab.protocols.staged import compile_split
from walllab.protocols.transfer import compile_transfer

COMPILERS = {
    "hierarchy": compile_layers,
    "distance": compile_distance,
    "presentation": compile_presentation,
    "transfer": compile_transfer,
    "staged": compile_split,
}


def compile_protocol(cfg, root):
    validate(cfg)
    return COMPILERS[PROTOCOLS["compilers"][cfg["run_id"]]](cfg, root)
