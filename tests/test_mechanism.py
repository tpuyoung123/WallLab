from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from walllab.analysis import groups, probes
from walllab.mechanism import intervene, masks, positions, prefill, question_positions, shuffled_delta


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
    base, features, bank = prefill(*args, layers=[0, 1], save_regions=["early"])
    assert features[0].tolist() == [[1.0], [6.0]]
    assert prefill(*args, patch=(0, "early", bank[0]["early"]))[0] == base
    assert prefill(*args, patch=(0, "early", bank[0]["early"] + 4))[0][0] == base[0] + 4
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


def test_capture_downstream_of_patch():
    model = Toy().eval()
    args = (model, {"input_ids": torch.tensor([[1, 2, 3]])}, [0, 1], dict(early=[0], late=[1], last=[2]))
    base, states, bank = prefill(*args, layers=[0, 1], save_regions=("early", "late"))
    assert set(bank[0]) == {"early", "late"}
    changed, post, empty = prefill(*args, layers=[1], patch=(0, "late", bank[0]["late"] + 3))
    assert empty == {} and changed[0] == base[0] + 3
    assert post[1][-1] == states[1][-1] + 3
    assert post[1][0] == states[1][0]
    with pytest.raises(ValueError, match="downstream"):
        prefill(*args, layers=[0], patch=(0, "early", bank[0]["early"]))
    assert prefill(*args)[0] == base


def test_masks_and_restoration():
    r = dict(early=[0, 1], middle=[2], late=[3], question=[4, 5], last=[6])
    causal, allowed, random = masks(r, "video-to-last", 123)
    assert (causal != allowed).sum() == 4
    assert torch.equal(allowed.sum(1), random.sum(1))
    assert random.diagonal().all() and not allowed[-1, :4].any()
    with pytest.raises(ValueError):
        masks(r, "last-to-video", 1)
    model = Toy()
    attn = model.layers[0].self_attn
    original = attn.forward
    with pytest.raises(RuntimeError):
        with intervene(model, 0, allowed):
            assert attn.forward != original
            raise RuntimeError()
    assert attn.forward == original


def test_timestamp_gaps():
    proc = SimpleNamespace(
        video_token_id=7,
        video_processor=SimpleNamespace(merge_size=2),
        tokenizer=SimpleNamespace(encode=lambda *args, **kw: [4, 5]),
    )
    feed = SimpleNamespace(
        input_ids=torch.tensor([[0, 7, 0, 7, 0, 7, 4, 5, 6]]), video_grid_thw=torch.tensor([[3, 2, 2]])
    )
    assert positions(proc, feed, "q", [2, 4]) == dict(
        early=[1], middle=[3], late=[5], question=[6, 7], last=[8]
    )
    with pytest.raises(ValueError):
        positions(proc, feed, "q", [1, 4])


def test_factorial_and_probe(tmp_path):
    records = []
    features = []
    c = dict(
        data=dict(frames=list(range(6)), cuts=[2, 4], views={"all": None}),
        analysis=dict(view="all", patch_layers=[0], patch_regions=["early", "late"], ridge=1.0),
        answers=["A", "B"],
    )
    for split in ["train", "test"]:
        for s in [0, 1]:
            for p in [0, 1]:
                path = tmp_path / f"{split}-{s}-{p}.npy"
                x = np.zeros((6, 2, 2, 3), dtype=np.uint8)
                x[:2] = s
                x[4:] = p
                np.save(path, x)
                records.append(
                    dict(
                        prompt="q",
                        group=split,
                        video=str(path),
                        strength=s,
                        pad=["NEAR", "FAR"][p],
                        answer=c["answers"][int(s != p)],
                        split=split,
                    )
                )
                features.append([s, p])
    assert len(groups(c, records)) == 2
    result = probes(dict(layer=np.array(features)), records, c)["layer"]
    assert result["composed"] == 1 and result["answer"] == 0.5
    with pytest.raises(ValueError, match="incomplete"):
        groups(c, records[:-1])
    x[0] = 7
    np.save(path, x)
    with pytest.raises(ValueError, match="factor changes"):
        groups(c, records)


def test_pooled_batch_matches_individual_hooks():
    from walllab.flow import pooled_forward

    model = Toy().eval()
    feed = dict(input_ids=torch.tensor([[1, 2, 3], [2, 3, 4]]))
    regions = dict(early=[0, 1], last=[2])
    logits, h = pooled_forward(model, feed, regions, [0, 1])
    for i in range(2):
        pair, features, _ = prefill(
            model, dict(input_ids=feed["input_ids"][i : i + 1]), [0, 1], regions, [0, 1]
        )
        assert logits[i].tolist() == pair
        assert torch.equal(h[i], torch.stack(list(features.values())))
    assert not any(layer._forward_hooks for layer in model.layers)


def test_distance_control_edges():
    from walllab.mechanism import control_edges

    causal = torch.ones(12, 12, dtype=torch.bool).tril()
    t = causal.clone()
    t[9:, :5] = False
    for width in [None, 4]:
        out = control_edges(causal, t, 7, width)
        assert torch.equal(out, control_edges(causal, t, 7, width))
        assert torch.equal(out.sum(1), t.sum(1))
        for q in [9, 10, 11]:
            for i in range(0, q, width or 12):
                s = slice(max(0, q - i - (width or 12)), q - i)
                a, b = ~t[q, s], ~out[q, s]
                assert a.sum() == b.sum()
                assert (a & b).sum() == max(0, 2 * int(a.sum()) - len(a))


def test_cache_free_suffix_replay():
    from walllab.mechanism import DecoderReplay

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Identity()

        def forward(self, x, attention_mask=None, **kwargs):
            if attention_mask is None:
                return x.cumsum(1)
            return attention_mask[0, 0].float() @ x

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([Block() for _ in range(4)])
            self.model.language_model.norm = nn.Identity()
            self.lm_head = nn.Identity()
            self.config = SimpleNamespace(vision_config=SimpleNamespace(deepstack_visual_indexes=[0]))

        def forward(self, input_ids, **kwargs):
            x = torch.stack([input_ids, -input_ids], 2).float()
            for layer in self.model.language_model.layers:
                x = layer(x, attention_mask=None)
            return SimpleNamespace(logits=x)

    model = Model().eval()
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    capture = DecoderReplay(model, dict(input_ids=ids), 1, dict(early=[0], last=[2]), [0, 1])
    ref = capture.replay(3)
    assert torch.equal(ref[0], capture.native)
    mask = torch.ones(3, 3, dtype=torch.bool).tril()
    assert torch.equal(ref[0], capture.replay(3, masks={2: mask})[0])
    mask[-1, 0] = False
    assert not torch.equal(ref[0], capture.replay(3, masks={2: mask})[0])
    donor = capture.inputs[2][0][:, :1]
    assert torch.equal(ref[0], capture.replay(3, patch=(1, "early", donor))[0])
    assert not torch.equal(ref[0], capture.replay(3, patch=(1, "early", donor.flip(0)))[0])
    assert torch.equal(capture.replay(3)[0], ref[0])
    assert not any(b._forward_pre_hooks for b in capture.layers)
