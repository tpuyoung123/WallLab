import pytest

from walllab.analysis.analysis_config import validate
from walllab.analysis.calibration import fit, parse_choice, pin
from walllab.analysis.decision_report import holm, score_block, sign_pvalue
from walllab.config.config_tree import ROOT, resolve


def factorial():
    return [
        dict(
            split="dev",
            view="M_mid",
            family="a",
            pad=pad,
            strength=s,
            gold=s == pos,
            logits=[-1.0 if s == pos else -3.0, 0.0],
            text="yes" if s == pos else " NO ",
            answer=s == pos,
        )
        for pos, pad in enumerate(("NEAR", "FAR"))
        for s in (0, 1)
    ]


def test_lock_and_shared_threshold(tmp_path):
    rows = factorial()
    result = fit(rows, "M_mid")
    assert result["raw_accuracy"] == 0.5
    assert result["threshold"] == -2 and result["dev_accuracy"] == 1
    path = tmp_path / "lock.json"
    pin(path, result)
    pin(path, result)
    with pytest.raises(ValueError, match="frozen"):
        pin(path, dict(result, threshold=0))
    for key, value in (("view", "B3"), ("split", "test")):
        with pytest.raises(ValueError, match="development"):
            fit([dict(rows[0], **{key: value}), *rows[1:]], "M_mid")


def test_scoring():
    rows = factorial()
    assert score_block(rows, "raw", -2)["strict_group"] == 0
    assert score_block(rows, "calibrated", -2)["strict_group"] == 1
    assert score_block(rows, "generated", 0)["strict_group"] == 1
    ties = score_block(rows, "calibrated", -1)
    assert ties["accuracy"] == 0.75 and ties["strict_group"] == 0
    assert ties["tie_to_False"] == 0.5 and ties["tie_to_True"] == 1
    assert parse_choice("YES.") is None
    rows[0].update(text="YES or NO", answer=None)
    scores = score_block(rows, "generated", 0)
    assert scores["NEAR"] == 0.5 and scores["FAR"] == 1 and scores["accuracy"] == 0.75
    assert scores["strict_group"] == 0 and scores["undecided"] == 0.25
    with pytest.raises(ValueError, match="factorial"):
        score_block(rows[:3], "generated", 0)


def test_family_statistics():
    assert sign_pvalue([0.5] * 64) == 1
    assert sign_pvalue([1, 0.5, 0.625]) == 0.25
    tests = [dict(p_one_sided=p) for p in [0.03, 0.01, 0.04]]
    holm(tests)
    assert [r["p_holm"] for r in tests] == pytest.approx([0.06, 0.03, 0.06])


def test_greedy_protocol():
    _, cfg = resolve(ROOT / "experiments/decision_calibration.yaml")
    validate(cfg)
    cfg["calibration"]["generation"]["greedy"] = False
    with pytest.raises(ValueError, match="generation"):
        validate(cfg)
