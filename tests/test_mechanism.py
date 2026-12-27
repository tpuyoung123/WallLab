import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from walllab.analysis.mechanism import (  # noqa: E402
    AttentionKnockout,
    blocked_pairs_mask,
    build_token_map,
    find_attention_layers,
    knockout_mask,
    knockout_readout,
    next_token_logprobs,
    random_control_mask,
    token_map_from_processor_inputs,
)

REPO = Path(__file__).resolve().parents[2]


class ToyAttn(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.d = d

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        b, s, d = hidden_states.shape
        q = self.q(hidden_states).view(b, s, 1, d).transpose(1, 2)
        k = self.k(hidden_states).view(b, s, 1, d).transpose(1, 2)
        v = self.v(hidden_states).view(b, s, 1, d).transpose(1, 2)
        mask = (
            torch.ones(s, s, dtype=torch.bool, device=hidden_states.device).tril()[None, None]
            if attention_mask is None
            else attention_mask
        )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, s, d)
        return self.o(out), None


class ToyLayer(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.self_attn = ToyAttn(d)


class ToyText(nn.Module):
    def __init__(self, vocab=32, d=8, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([ToyLayer(d) for _ in range(layers)])
        self.head = nn.Linear(d, vocab)

    def forward(self, input_ids, use_cache=False, **kwargs):
        h = self.embed(input_ids)
        for layer in self.layers:
            delta, _ = layer.self_attn(hidden_states=h, attention_mask=None)
            h = h + delta
        return SimpleNamespace(logits=self.head(h))


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = ToyText()

    def forward(self, input_ids, use_cache=False, **kwargs):
        return self.language_model(input_ids, use_cache=use_cache, **kwargs)


class MechanismTests(unittest.TestCase):
    def test_token_map_and_knockout_targets(self):
        ids = [10, 11, 151652] + [151656] * 8 + [151653] + [12, 13, 14, 15]
        tm = build_token_map(ids, video_grids=[[2, 4, 4]], merge_size=2)
        self.assertEqual(len(tm.blocks), 1)
        b = tm.blocks[0]
        self.assertEqual((b.kind, b.grid, b.token_start, b.token_end), ("video", (2, 4, 4), 3, 11))
        self.assertEqual(b.temporal_slices, [(3, 7), (7, 11)])
        self.assertEqual(tm.question_positions, [12, 13, 14])
        self.assertEqual(tm.last_positions, [15])
        self.assertEqual(len(tm.vision_positions), 8)

        blocked = blocked_pairs_mask(tm, "cross-frame")
        self.assertTrue(blocked[7, 3].item())
        self.assertTrue(blocked[10, 6].item())
        self.assertFalse(blocked[5, 4].item())
        allowed = knockout_mask(tm, "cross-frame")
        self.assertFalse(allowed[8, 4].item())
        self.assertTrue(allowed[5, 4].item())
        self.assertTrue(allowed[12, 3].item())

        vq = knockout_mask(tm, "video-to-question")
        self.assertFalse(vq[12, 3].item())
        self.assertTrue(vq[12, 0].item())
        self.assertTrue(vq[15, 3].item())
        vl = knockout_mask(tm, "video-to-last")
        self.assertFalse(vl[15, 3].item())
        self.assertTrue(vl[15, 12].item())
        ql = knockout_mask(tm, "question-to-last")
        self.assertFalse(ql[15, 12].item())
        self.assertTrue(ql[15, 3].item())
        vql = knockout_mask(tm, "vql-to-ql")
        self.assertFalse(vql[15, 12].item())
        self.assertTrue(vql[15, 3].item())
        self.assertFalse(vql[4, 12].item())  # upper triangle already causal-blocked
        with self.assertRaises(ValueError):
            build_token_map(ids, video_grids=[[1, 4, 4]], merge_size=2)

    def test_random_control_mask_matches_block_count(self):
        ids = [10, 151652] + [151656] * 8 + [151653] + [11, 12, 13]
        tm = build_token_map(ids, video_grids=[[2, 4, 4]], merge_size=2)
        target = knockout_mask(tm, "cross-frame")
        casual = torch.ones((tm.seq_len, tm.seq_len), dtype=torch.bool).tril()
        n_target = int((casual & ~target).sum().item())
        r1 = random_control_mask(tm, "cross-frame", seed=7, allowed_ref=target)
        r2 = random_control_mask(tm, "cross-frame", seed=7, allowed_ref=target)
        self.assertTrue(torch.equal(r1, r2))
        self.assertEqual(int((casual & ~r1).sum().item()), n_target)
        self.assertFalse(torch.any(r1 & ~casual))
        self.assertGreater(n_target, 0)

    def test_attention_knockout_identity_and_effect(self):
        torch.manual_seed(0)
        model = ToyModel()
        seq = 13
        ids = torch.randint(0, 32, (1, seq))
        candidates = [0, 1]
        base = next_token_logprobs(model, {"input_ids": ids}, candidates)
        self.assertAlmostEqual(base["margin"], base["logprobs"][0] - base["logprobs"][1], places=6)
        causal = torch.ones(seq, seq, dtype=torch.bool).tril()
        self.assertEqual(len(find_attention_layers(model)), 2)
        with AttentionKnockout(model, causal):
            ident = next_token_logprobs(model, {"input_ids": ids}, candidates)
        for k in candidates:
            self.assertAlmostEqual(ident["logits"][k], base["logits"][k], places=5)
        blocked = causal.clone()
        blocked[-1, :4] = False
        ko = knockout_readout(model, {"input_ids": ids}, candidates, blocked, layer_indices=[1])
        self.assertGreater(
            abs(ko["logits"][0] - base["logits"][0]) + abs(ko["logits"][1] - base["logits"][1]), 0
        )
        # hooks are restored after the context manager
        after = next_token_logprobs(model, {"input_ids": ids}, candidates)
        for k in candidates:
            self.assertAlmostEqual(after["logits"][k], base["logits"][k], places=6)
        with self.assertRaises(ValueError):
            with AttentionKnockout(model, causal[: seq - 1, : seq - 1]):
                next_token_logprobs(model, {"input_ids": ids}, candidates)

    def test_processor_image_token_map(self):
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(str(REPO / "models/Qwen3-VL-4B-Instruct"), local_files_only=True)
        text = proc.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Where is the object? Answer YES or NO."},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        out = proc(
            text=[text], images=[np.zeros((64, 64, 3), dtype=np.uint8)], return_tensors="pt", do_resize=False
        )
        tm = token_map_from_processor_inputs(out, proc)
        self.assertEqual(len(tm.blocks), 1)
        b = tm.blocks[0]
        self.assertEqual((b.kind, b.num_tokens), ("image", 4))
        self.assertEqual(b.grid, (1, 4, 4))
        self.assertGreater(len(tm.question_positions), 0)
        self.assertEqual(tm.last_positions, [tm.seq_len - 1])

    def test_processor_video_slices_token_map(self):
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(str(REPO / "models/Qwen3-VL-4B-Instruct"), local_files_only=True)
        text = proc.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": "Which clip is farther? Answer A or B."},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        video = np.zeros((10, 64, 64, 3), dtype=np.uint8)
        out = proc(
            text=[text],
            videos=[video],
            do_resize=False,
            return_tensors="pt",
            video_metadata=[dict(fps=30, frames_indices=list(range(10)), total_num_frames=10)],
        )
        tm = token_map_from_processor_inputs(out, proc)
        self.assertEqual(len(tm.blocks), 1)
        b = tm.blocks[0]
        self.assertEqual((b.kind, b.grid, b.num_tokens, len(b.temporal_slices)), ("video", (2, 4, 4), 8, 2))
        self.assertEqual([e - s for s, e in b.temporal_slices], [4, 4])
        self.assertGreater(b.temporal_slices[1][0], b.temporal_slices[0][1])
        allowed = knockout_mask(tm, "cross-frame")
        q = b.temporal_slices[1][0]
        k = b.temporal_slices[0][0]
        self.assertFalse(allowed[q, k].item())
        self.assertTrue(allowed[b.temporal_slices[0][0] + 1, b.temporal_slices[0][0]].item())


if __name__ == "__main__":
    unittest.main()
