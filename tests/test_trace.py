from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from walllab.analysis.counterfactual import verify_block
from walllab.analysis.linear_probe import probe, summarize
from walllab.analysis.residual import prefill
from walllab.analysis.trace import question_positions, shuffled_delta


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Identity()

    def forward(self, x):
        return x.cumsum(dim=1)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.layers = nn.ModuleList([Layer(), Layer()])

    def forward(self, input_ids, **kwargs):
        x = input_ids.unsqueeze(-1).float() * self.scale
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(logits=torch.cat([x, -x], dim=-1))


def test_residual_hook_restores_after_failure():
    model = Toy().eval()
    args = (model, {"input_ids": torch.tensor([[1, 2, 3]])}, [0, 1], dict(early=[0], last=[2]))
    base, features, bank = prefill(*args, layers=[0, 1])
    assert features[0].tolist() == [[1.0], [6.0]]
    assert prefill(*args, patch=(0, "early", bank[0]))[0] == base
    assert prefill(*args, patch=(0, "early", bank[0] + 4))[0][0] == base[0] + 4
    with pytest.raises(ValueError, match="invalid donor"):
        prefill(*args, patch=(0, "early", torch.zeros(2, 1)))
    assert not model.layers[0]._forward_hooks and prefill(*args)[0] == base


def test_controls_and_question_tokens():
    x = torch.arange(20.0).reshape(10, 2)
    noise = shuffled_delta(x, x * 3, 2)
    assert torch.allclose((noise - x).norm(), (x * 2).norm())
    assert not torch.equal(noise, x * 3)
    assert question_positions([0, 5, 6, 8], [5, 6]) == [1, 2]
    with pytest.raises(ValueError, match="ambiguous"):
        question_positions([0, 5, 6, 5, 6], [5, 6])


def factorial():
    rows = []
    for s in [0, 1]:
        for pad in ["NEAR", "FAR"]:
            inputs = {
                v: dict(
                    layout="L",
                    **{kind: [s if v == "M_mid" else "blank", "gray", pad] for kind in ["raw", "processed"]},
                )
                for v in ["M_mid", "B3"]
            }
            rows.append(
                dict(
                    strength=s,
                    pad=pad,
                    inputs=inputs,
                    family="a",
                    split="test",
                    e=0.2 + s * 0.3,
                    gold=s == int(pad == "FAR"),
                )
            )
    return rows


def test_factorial_rejects_input_drift():
    rows = factorial()
    verify_block(rows)
    rows[0]["inputs"]["M_mid"]["layout"] = "different time"
    with pytest.raises(ValueError, match="timing"):
        verify_block(rows)
    rows = factorial()
    for v in ("M_mid", "B3"):
        rows[0]["inputs"][v]["processed"][2] = "changed"
    with pytest.raises(ValueError, match="late mismatch"):
        verify_block(rows)


def test_probe_split_and_blank():
    rows = [
        dict(r, family=sp, split=sp, view=v, obs=dict(d=1, normal=2, vertical=-1, height=2))
        for sp in ("train", "dev", "test")
        for v in ("M_mid", "B3")
        for r in factorial()
    ]
    x = np.array([r["strength"] if r["view"] == "M_mid" else 0 for r in rows])[:, None, None, None]
    results = probe(rows, x, [0], ["early"])
    assert [r["accuracy"]["strength"] for r in results if r["labels"] == "true"] == [1, 0.5, 1, 0.5]
    rows[0]["family"] = "test"
    with pytest.raises(ValueError, match="family leakage"):
        probe(rows, x, [0], ["early"])


def test_signed_paired_summary():
    common = dict(
        family="a",
        layer=4,
        view="M_mid",
        pad="NEAR",
        baseline=[0, 0],
        self_patch=[0, 0],
        fixed_early=[0, 0],
        shuffled=[0, 0],
        signed_delta=1,
    )
    effects = [dict(common, donor_gold=x > 0, patched=[x, 0], donor_baseline=[2 * x, 0]) for x in (-1, 1)]
    result = summarize(effects)[0]
    assert result["signed_input"] == 2 and result["minus_shuffled"] == 1
    with pytest.raises(ValueError, match="reverse"):
        summarize(effects[:1])


def test_capture_downstream_of_patch():
    model = Toy().eval()
    args = (model, {"input_ids": torch.tensor([[1, 2, 3]])}, [0, 1], dict(early=[0], late=[1], last=[2]))
    base, states, bank = prefill(*args, layers=[0, 1], save_region=("early", "late"))
    assert set(bank[0]) == {"early", "late"}
    changed, post, empty = prefill(
        *args, layers=[1], patch=(0, "late", bank[0]["late"] + 3), save_region=None
    )
    assert empty == {} and changed[0] == base[0] + 3
    assert post[1][-1] == states[1][-1] + 3
    assert post[1][0] == states[1][0]
    with pytest.raises(ValueError, match="downstream"):
        prefill(*args, layers=[0], patch=(0, "early", bank[0]["early"]))
    assert prefill(*args)[0] == base
