"""V5 data contract and regressions for native, text and simulated inputs."""

import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from walllab.data.dataset import processor_media_kwargs, render_media
from walllab.training.train import config, parse_eval_answer, preflight

ROOT = Path(__file__).resolve().parents[2]


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config(
            Path(__file__).resolve().parents[1] / "configs/train/wall_stage2_mid_v5_instruct_lora.yaml"
        )
        cls.rows = list(
            map(
                json.loads,
                (ROOT / "outputs/training_v5/pilot_v5.jsonl").read_text().splitlines(),
            )
        )

    def test_pins(self):
        self.assertEqual(
            preflight(self.cfg, False, False)["dataset"]["split_counts"],
            {"train": 4800, "dev": 604},
        )

    def test_modality(self):
        for r in self.rows:
            self.assertEqual(not r["media"], r["task"] in ("match", "interval"))
            if r["arm"] == "B3":
                self.assertEqual(r["task"], "early_visibility")
            if r["task"] == "autonomous":
                self.assertIn(r["messages"][1]["content"], ["YES", "NO"])

    def test_direction_timestamps(self):
        times = Counter()
        for r in self.rows:
            if r["task"] != "direction":
                continue
            ix = r["media"][0]["indices"]
            times[tuple(t - ix[0] for t in ix), r["answer_token"]] += 1
        self.assertEqual(times, {(tuple(range(0, 12, 2)), a): 60 for a in ("AWAY", "TOWARD")})

    def test_dev(self):
        rx = self.cfg["evaluation"]["parse"]
        for r in self.rows:
            if r["split"] == "dev":
                self.assertEqual(
                    parse_eval_answer(r["messages"][1]["content"], rx, ["YES", "NO"]),
                    r["answer_token"],
                )
        self.assertIsNone(parse_eval_answer("ANSWER: OCCLUDED", rx, ["YES", "NO"]))

    def test_sim_content_and_tampering(self):
        m = next(x["media"][0] for x in self.rows if x["group"] == "T7")
        raw = render_media(m)
        self.assertTrue((raw[16:24] == 127).all())
        self.assertEqual(processor_media_kwargs([m], [raw])["video_metadata"][0]["fps"], 150)
        with patch("walllab.dataset.np.load", return_value=np.zeros_like(raw)):
            with self.assertRaises(ValueError):
                render_media(m)
