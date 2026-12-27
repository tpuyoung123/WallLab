import numpy as np
import pytest

from walllab.analysis.analysis_config import validate
from walllab.analysis.composition_report import combine, fit, labels
from walllab.config.config_tree import ROOT, resolve


def test_factorial():
    grid = [dict(strength=i, pad=p, gold=(i == j)) for i in (0, 1) for j, p in enumerate(("NEAR", "FAR"))]
    y = labels(grid)
    assert combine(y[:, 0], y[:, 1]).tolist() == [True, False, False, True]
    assert np.array_equal(combine(1 - y[:, 0], 1 - y[:, 1]), y[:, 2])
    assert np.all(combine(1 - y[:, 0], y[:, 1]) != y[:, 2])
    grid[0]["gold"] = False
    with pytest.raises(ValueError, match="factorial"):
        labels(grid)


def test_frozen_factors():
    _, cfg = resolve(ROOT / "experiments/factor_composition.yaml")
    validate(cfg)
    x = np.tile(np.eye(4), (5, 1))
    y = x[:, :3]
    predict = fit(x, y, cfg)
    result = predict(x.reshape(5, 4, 4))
    assert result.shape == (5, 4, 6)
    assert np.array_equal(result[0, :, :3] >= 0.5, y[:4])
    assert np.allclose(result[0], predict(x[:4]))
    cfg["composition"]["downstream_layer"] = cfg["activation_patching"]["layers"][0]
    with pytest.raises(ValueError, match="composition"):
        validate(cfg)
