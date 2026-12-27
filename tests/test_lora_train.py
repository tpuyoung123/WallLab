import unittest
from pathlib import Path

from walllab.training.train import compute_metrics, loop_flag, lr_factor, parse_eval_answer  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

PARSE = r"ANSWER\s*[:：]\s*\**\s*([A-Za-z]+)\b"


class LoraTrainHelperTests(unittest.TestCase):
    def test_parse_eval_answer_uses_text_after_think(self):
        self.assertEqual(parse_eval_answer("reasoning</think>\nANSWER: **yes**", PARSE, ["YES", "NO"]), "YES")
        self.assertEqual(
            parse_eval_answer("ANSWER: NO\nwait </think>\nANSWER: YES", PARSE, ["YES", "NO"]), "YES"
        )
        self.assertIsNone(parse_eval_answer("reasoning only", PARSE, ["YES", "NO"]))
        self.assertIsNone(parse_eval_answer("ANSWER: MAYBE", PARSE, ["YES", "NO"]))

    def test_loop_flag(self):
        self.assertFalse(loop_flag("The object is near the wall.\nANSWER: YES"))
        self.assertTrue(loop_flag("wait " * 20))
        self.assertTrue(loop_flag("same line\n" * 5))

    def test_compute_metrics(self):
        rows = [
            dict(task="A", gold="YES", answer="YES", loop_flag=False, new_tokens=4),
            dict(task="A", gold="NO", answer="NO", loop_flag=False, new_tokens=6),
            dict(task="B", gold="LEFT", answer=None, loop_flag=True, new_tokens=12),
            dict(task="B", gold="RIGHT", answer="RIGHT", loop_flag=False, new_tokens=8),
        ]
        m = compute_metrics(
            rows, ["parse_rate", "accuracy", "balanced_accuracy", "loop_rate", "mean_new_tokens"]
        )
        self.assertAlmostEqual(m["parse_rate"], 0.75)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["balanced_accuracy"], (1 + 1 + 0 + 1) / 4)
        self.assertAlmostEqual(m["loop_rate"], 0.25)
        self.assertAlmostEqual(m["mean_new_tokens"], 7.5)

    def test_lr_factor_warmup_and_cosine(self):
        vals = [lr_factor(s, 100, 10) for s in range(100)]
        self.assertAlmostEqual(vals[0], 0.1)
        self.assertGreater(vals[9], vals[0])
        self.assertAlmostEqual(max(vals), 1.0)
        self.assertLess(vals[70], vals[30])
        self.assertGreaterEqual(min(vals), 0.0)


if __name__ == "__main__":
    unittest.main()
