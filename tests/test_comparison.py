from itertools import product

import pytest
import torch

from walllab.analysis.comparison import interval, measurements
from walllab.analysis.trace import matched_mask
from walllab.config.settings import settings


def test_random_control():
    causal = torch.ones((20, 20), dtype=torch.bool).tril()
    allowed = causal.clone()
    allowed[6:, 1:6] = False
    control = matched_mask(causal, allowed, 42)
    assert control.diagonal().all()
    assert not (control & ~causal).any()
    assert torch.equal(allowed.sum(1), control.sum(1))
    assert torch.equal(control, matched_mask(causal, allowed, 42))
    assert not torch.equal(control, allowed)


def test_directions_controls_and_scene_weighting():
    rows, effects = [], []
    for i, (pad, gold) in enumerate(product(("NEAR", "FAR"), (True, False))):
        signed = 1 if gold else -1
        ko = dict(
            layer=3,
            baseline=[0, 0],
            identity=[0, 0],
            blocked=[-signed, 0],
            random=[signed, 0],
            overlap=2,
            edges=4,
        )
        rows.append(
            dict(
                split="test",
                i=i,
                family="a",
                view="visible",
                pad=pad,
                gold=gold,
                logits=[0, 0],
                knockout=[ko],
            )
        )
        effects.append(
            dict(
                family="a",
                view="visible",
                layer=3,
                pad=pad,
                recipient=i,
                donor=i ^ 1,
                donor_gold=not gold,
                baseline=[0, 0],
                donor_baseline=[0, 0],
                signed_delta=3,
                patched=[-3 * signed, 0],
                shuffled=[-signed, 0],
            )
        )
    out = measurements(rows, effects)
    for key in ("patch_minus_shuffled", "knockout_minus_random"):
        assert out[key, 3, "visible", "all"] == {"a": 2}
    assert out["logit_accuracy_half_ties", None, "visible", "all"] == {"a": 0.5}
    assert interval([2], dict(seed=1, bootstrap=10, confidence=0.9))["interval"] == [2, 2]
    effects[0]["donor"] = 2
    with pytest.raises(ValueError, match="pair"):
        measurements(rows, effects)


def test_settings_override(tmp_path):
    path = tmp_path / "local.yaml"
    path.write_text("paths: {artifacts: /tmp/other}")
    assert settings(path)["paths"]["artifacts"] == "/tmp/other"
    for text in ["paths: {typo: 1}", "paths: {artifacts: true}"]:
        path.write_text(text)
        with pytest.raises(ValueError):
            settings(path)


def test_runtime_change_requires_new_directory(tmp_path):
    from walllab.config.core import read, write
    from walllab.config.settings import record_runtime

    record_runtime(tmp_path)
    record_runtime(tmp_path)
    path = tmp_path / "runtime.resolved.json"
    saved = read(path)
    saved["physical"]["gray"] += 1
    write(path, saved)
    with pytest.raises(ValueError, match="runtime settings changed"):
        record_runtime(tmp_path)


def test_frozen_compiler_inventory():
    from walllab.config.settings import PROTOCOLS, frozen
    from walllab.protocols.registry import COMPILERS

    assert PROTOCOLS["compilers"].keys() == PROTOCOLS["files"].keys()
    assert set(PROTOCOLS["compilers"].values()) == set(COMPILERS)
    for name in PROTOCOLS["compilers"]:
        assert frozen(name)["run_id"] == name
