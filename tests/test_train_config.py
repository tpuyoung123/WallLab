import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from walllab.config.core import file_sha  # noqa: E402
from walllab.training.train import (  # noqa: E402
    TARGET_MODULES,
    config,
    preflight,
    visual_tokens,
)

REPO = Path(__file__).resolve().parents[2]
WALLLAB = Path(__file__).resolve().parents[1]

CFG_PATH = WALLLAB / "configs/train/wall_stage1_pilot_lora.yaml"


class TrainConfigTests(unittest.TestCase):
    def test_stage1_yaml_normalizes_and_pins_frozen_files(self):
        cfg = config(CFG_PATH)
        self.assertEqual(cfg["schema"], "wall_lora_train_v1")
        self.assertEqual(cfg["version"], 1)
        self.assertEqual(cfg["run_id"], "wall_stage1_pilot_lora_20261222")
        self.assertEqual(cfg["lora"]["rank"], 16)
        self.assertEqual(cfg["lora"]["alpha"], 32)
        self.assertEqual(cfg["lora"]["target_modules"], list(TARGET_MODULES))
        self.assertTrue(cfg["lora"]["freeze"]["vision"])
        self.assertTrue(cfg["lora"]["freeze"]["merger"])
        self.assertFalse(cfg["training"]["packing"])
        self.assertTrue(cfg["training"]["gradient_checkpointing"])
        self.assertEqual(cfg["training"]["max_seq_length"], 2048)
        eff = cfg["training"]["per_device_train_batch_size"] * cfg["training"]["gradient_accumulation_steps"]
        self.assertEqual(eff, 32)
        ds = cfg["dataset"]
        for key, pin_key in (
            ("pilot", "pilot_sha256"),
            ("manifest", "manifest_sha256"),
            ("audit", "audit_sha256"),
        ):
            self.assertEqual(file_sha(WALLLAB / ds[key]), ds[pin_key], key)

    def test_preflight_dataset_and_pins(self):
        cfg = config(CFG_PATH)
        receipt = preflight(cfg, check_tokens=False, check_model_hashes=False)
        self.assertEqual(receipt["schema"], "wall_lora_train_preflight_v1")
        self.assertEqual(receipt["dataset"]["split_counts"], {"train": 1800, "dev": 200})
        self.assertEqual(receipt["dataset"]["groups"]["A_static_visibility"], 500)
        self.assertEqual(receipt["dataset"]["groups"]["B_motion_temporal"], 700)
        self.assertEqual(receipt["dataset"]["groups"]["C_dynamics_ocp"], 500)
        self.assertEqual(receipt["dataset"]["groups"]["D_counterfactual"], 200)
        self.assertEqual(receipt["dataset"]["groups"]["E_replay"], 100)
        self.assertEqual(receipt["training"]["effective_batch_size"], 32)
        self.assertEqual(receipt["evaluation"]["split"], "dev")
        self.assertFalse(receipt["token_budget"]["checked"])
        self.assertFalse(receipt["model"]["model_hashes_checked"])

    def test_duplicate_yaml_key_rejected(self):
        text = CFG_PATH.read_text(encoding="utf-8").replace("  rank: 16\n", "  rank: 16\n  rank: 16\n", 1)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dup.yaml"
            p.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate YAML key"):
                config(p)

    def _write_mutated(self, td, mutate):
        raw = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
        mutate(raw)
        p = Path(td) / "bad.yaml"
        p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return p

    def test_unknown_key_rejected(self):
        with tempfile.TemporaryDirectory() as td:

            def mutate(raw):
                raw["training"]["typo_learning_rate"] = 1e-4

            p = self._write_mutated(td, mutate)
            with self.assertRaisesRegex(ValueError, "unexpected keys"):
                config(p)

    def test_invalid_values_rejected(self):
        cases = [
            ("packing_true", lambda r: r["training"].__setitem__("packing", True)),
            ("loss_no_reasoning", lambda r: r["training"].__setitem__("loss_on_reasoning", False)),
            (
                "gradient_checkpointing_false",
                lambda r: r["training"].__setitem__("gradient_checkpointing", False),
            ),
            ("lr_too_high", lambda r: r["training"].__setitem__("learning_rate", 0.01)),
            (
                "batch_too_small",
                lambda r: r["training"].update(per_device_train_batch_size=1, gradient_accumulation_steps=1),
            ),
            ("epochs_zero", lambda r: r["training"].__setitem__("epochs", 0)),
            ("bad_target", lambda r: r["lora"].__setitem__("target_modules", ["q_proj", "bad_proj"])),
            ("alpha_below_rank", lambda r: r["lora"].__setitem__("alpha", 8)),
            ("bad_parse", lambda r: r["evaluation"].__setitem__("parse", "ANSWER")),
            ("bad_metric", lambda r: r["evaluation"].__setitem__("metrics", ["unknown_metric"])),
            ("bad_template", lambda r: r["model"].__setitem__("chat_template", "default")),
            ("absolute_pilot", lambda r: r["dataset"].__setitem__("pilot", "/tmp/pilot.jsonl")),
        ]
        for name, mutate in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                p = self._write_mutated(td, mutate)
                with self.assertRaises(ValueError):
                    config(p)

    def test_frozen_digest_mismatch_rejected(self):
        cfg = copy.deepcopy(config(CFG_PATH))
        cfg["dataset"]["pilot_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen digest mismatch"):
            preflight(cfg, check_tokens=False, check_model_hashes=False)

    def test_visual_token_math(self):
        patch, merge, temp = 16, 2, 2
        img = {"kind": "image", "size": [256, 256], "indices": [0]}
        self.assertEqual(visual_tokens(img, patch, merge, temp), 64)
        for n, expected in ((12, 384), (24, 768), (32, 1024)):
            vid = {"kind": "video", "size": [256, 256], "indices": list(range(n))}
            self.assertEqual(visual_tokens(vid, patch, merge, temp), expected)


if __name__ == "__main__":
    unittest.main()
