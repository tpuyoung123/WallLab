from collections import Counter

import pytest
import torch

from walllab.analysis.analysis_config import validate
from walllab.analysis.confirmation import path_masks
from walllab.config.config_tree import ROOT, resolve


def test_binned_masks():
    width = 6
    regions = dict(early=[1, 2, 4, 5, 7], late=[12, 13, 14], question=[17, 18], last=[19])
    for dest in ("late", "question", "last"):
        causal, target, control = path_masks(20, regions, dest, width, 71)
        assert torch.equal(control, path_masks(20, regions, dest, width, 71)[2])
        assert control.diagonal().all() and not (control & ~causal).any()
        assert not torch.equal(control, target)
        for q in range(len(target)):

            def blocked(mask):
                return (causal[q] & ~mask[q]).nonzero().flatten().tolist()

            assert blocked(target) == (regions["early"] if q in regions[dest] else [])

            def bins(mask):
                return Counter((q - k - 1) // width for k in blocked(mask))

            assert bins(target) == bins(control)


def test_preflight_rejects_noncausal_or_degenerate_masks():
    with pytest.raises(ValueError, match="non-causal"):
        path_masks(10, dict(early=[3, 4], late=[4]), "late", 3, 1)
    with pytest.raises(ValueError, match="degenerate"):
        path_masks(10, dict(early=[3, 4], late=[9]), "late", 1, 1)


def test_followup_rejects_invalid_target():
    _, cfg = resolve(ROOT / "experiments/pathway_confirmation.yaml")
    cfg["followup"]["targets"] = ["early"]
    with pytest.raises(ValueError):
        validate(cfg)
