from types import SimpleNamespace

import numpy as np
import pytest
import torch

from walllab.flow import interaction, logit_lens, quartet_indices
from walllab.scan import ScanReplay, windows


def test_factor_and_interaction():
    rows = [
        dict(group="scene", truth={"height_class": v}, pad=p, answer=y)
        for v, p, y in [(1, "FAR", "YES"), (0, "NEAR", "YES"), (1, "NEAR", "NO"), (0, "FAR", "NO")]
    ]
    order = quartet_indices(rows, "height_class", "YES")
    assert order.tolist() == [[1, 3, 2, 0]]
    # A constant or additive pad / trajectory bias must cancel.
    assert interaction(np.array([8, 2, 4, 6]), order).item() == 0
    assert interaction(np.array([1, 1, -1, -1]), order).item() == 1
    with pytest.raises(ValueError):
        quartet_indices(rows[:-1], "height_class", "YES")
    with pytest.raises(ValueError):
        quartet_indices(rows + [rows[0]], "height_class", "YES")


def test_lens_uses_full_vocab():
    obj = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(norm=torch.nn.Identity())),
        lm_head=torch.nn.Identity(),
    )
    x = torch.tensor([[[1.0, 3.0, 2.0, 4.0]]])
    z = logit_lens(obj, x, [0, 2])
    assert torch.equal(z[0, 0, 4:], torch.tensor([4.0, 3.0]))
    assert torch.allclose(z[0, 0, 2:4], torch.log_softmax(x, -1)[0, 0, [0, 2]])
    assert windows(11, 4, 4) == [(0, 4), (4, 8), (7, 11)]
    with pytest.raises(ValueError):
        windows(10, 4, 5)


@torch.inference_mode()
def test_qwen_prefix_replay_with_visual_injection():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(12)
    cfg = Qwen3VLConfig(
        text_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            num_hidden_layers=4,
            vocab_size=64,
            rope_scaling=dict(rope_type="default", mrope_section=[2, 2, 4]),
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            out_hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1],
        ),
        video_token_id=45,
        image_token_id=44,
        vision_start_token_id=42,
        vision_end_token_id=43,
    )
    model = Qwen3VLForConditionalGeneration(cfg).eval()
    tokens = torch.tensor([[3, 42, 45, 45, 45, 45, 43, 5, 6]])
    batch = dict(
        input_ids=tokens,
        pixel_values_videos=torch.randn(16, 24),
        video_grid_thw=torch.tensor([[1, 4, 4]]),
        attention_mask=torch.ones_like(tokens),
    )
    replay = ScanReplay(model, batch, [1, 2])
    assert len(replay.inject) == 2
    s, y = replay.replay((0, 4), replay.causal, 0)
    torch.testing.assert_close(s, replay.last)
    torch.testing.assert_close(y, replay.native)
    mask = replay.causal.clone()
    mask[4:6, 2:4] = False
    a, b = replay.replay((0, 2), mask, 0)
    c, d = replay.replay((0, 2), mask, 4)
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)
    assert not torch.equal(y, b)
    assert not any(layer._forward_pre_hooks for layer in replay.lm.layers)


def test_nominate_uses_worst_control_and_covers_window():
    from walllab.scan import nominate

    rows = [
        dict(path=p, window=[4, 8], comparison=k, loss=x)
        for p, losses in [("large", [0.9, 0.8, -0.1]), ("stable", [0.2, 0.1, 0.15])]
        for k, x in zip(["raw", "low", "distance"], losses)
    ]
    z = nominate(dict(effects=rows))
    assert z["path"] == "stable"
    assert z["windows"] == [[4, 8], [4, 6], [5, 7], [6, 8], [4, 5], [5, 6], [6, 7], [7, 8]]
    with pytest.raises(ValueError):
        nominate(dict(effects=rows[:-1]))
