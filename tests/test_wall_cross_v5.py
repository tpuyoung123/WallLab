import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer

from tests import archived_config as config
from walllab.config.core import file_sha, read
from walllab.inference.backend import parse_generated, yesno_readout

ROOT = Path(__file__).resolve().parents[2]


class CrossV5(unittest.TestCase):
    def test_schedule_and_config(self):
        base = Path(__file__).resolve().parents[1]
        cfg = config(base / "configs/wall_ocp_cross_v5_20261226.yaml")
        path = base / cfg["dataset"]["cohort"]
        self.assertEqual(file_sha(path), cfg["dataset"]["sha256"])
        self.assertNotIn("adapter", cfg["models"]["qwen3_4b_instruct"])
        self.assertEqual(len(read(path)["pairs"]), 45)
        for pair in read(path)["pairs"]:
            for clip in pair["clips"]:
                r, k = clip["indices"][22], clip["indices"][-1]
                ix = clip["schedules"]["cross_v5"]["indices"]
                self.assertEqual(len(ix), 32)
                self.assertEqual(sorted(set(ix)), ix)
                self.assertEqual(ix[15:17], [130, 131])
                self.assertEqual(ix[23:], [r - 1, r, r + 20, *range(k - 5, k + 1)])
        ans = cfg["answers"]["binary"]
        for text, expected in [
            ("YES", "YES"),
            ("No.", "NO"),
            ("EARLY_REBOUND: OCCLUDED\nLATE_PAD: NEAR\nANSWER: NO", "NO"),
            ("ANSWER: OCCLUDED", None),
        ]:
            self.assertEqual(parse_generated(ans, text)[0], expected)

    def test_logits_at_generated_answer(self):
        tok = Tokenizer.from_file(str(ROOT / "models/Qwen3-VL-4B-Instruct/tokenizer.json"))

        class T:
            def encode(self, x, add_special_tokens=False):
                return tok.encode(x).ids

        for text, choice in [("YES", "YES"), ("ANSWER: NO", "NO"), ("Yes.", "YES")]:
            ids = torch.tensor(tok.encode(text).ids)
            step = next(i for i, t in enumerate(ids) if tok.decode([int(t)]).strip().upper() == choice)
            scores = torch.zeros(len(ids), 2, 152000)
            scores[step, 1, ids[step]] = 2
            obs = yesno_readout(T(), ids, choice, scores, 1)
            self.assertEqual(obs["step"], step)
            self.assertEqual(obs["margin"], 2 if choice == "YES" else -2)
        self.assertIsNone(yesno_readout(T(), torch.tensor(tok.encode("YES YES").ids), "YES", None, 0))
