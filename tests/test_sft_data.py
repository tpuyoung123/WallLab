import copy
import json
import unittest
from pathlib import Path

import numpy as np

import walllab.data.cohort as cohort
from walllab.data.dataset import (  # noqa: E402
    GENERATION_MARKER,
    SFTCollator,
    SFTDataset,
    make_sft_dataset,
    render_media,
)
from walllab.training.train import config, resolve  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
WALLLAB = Path(__file__).resolve().parents[1]

CFG_PATH = WALLLAB / "configs/train/wall_stage1_pilot_lora.yaml"


class SFTDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor

        cfg = config(CFG_PATH)
        cls.cfg = cfg
        cls.proc = AutoProcessor.from_pretrained(str(resolve(cfg["model"]["path"])), local_files_only=True)
        lines = resolve(cfg["dataset"]["pilot"]).read_text(encoding="utf-8").splitlines()
        cls.all_records = [json.loads(line) for line in lines if line.strip()]

    def _sample(self, task, extra=None):
        for r in self.all_records:
            if r["task"] == task and r["split"] == "train" and (extra is None or extra(r)):
                return r
        self.fail(f"sample not found for {task}")

    def test_render_media_matches_walllab_transform_order(self):
        curtain = self._sample("L1_curtain_detection", lambda r: r["answer_token"] == "YES")
        m = curtain["media"][0]
        out = render_media(m)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (len(m["indices"]), 256, 256, 3))
        raw = np.stack([cohort.decode(m["video_abs"], m["indices"], 30.0)[i] for i in m["indices"]])
        raw[0:22] = 127
        expected = cohort.transform(raw, {"crop": m["crop"], "size": m["size"]}, "bicubic")
        np.testing.assert_array_equal(out, expected)
        self.assertTrue(np.all(out[:20] == 127), "early hidden slots should be uniform gray 127")
        self.assertFalse(np.all(out[-1] == 127), "last slot must remain visible scene")

        mc = self._sample("L4a_screen_direction", lambda r: r["media"][0]["crop"] and r["media"][0]["flip"])[
            "media"
        ][0]
        mc2 = self._sample("L4b_span_compare", lambda r: r["media"][0]["reverse"])["media"][0]
        raw_f = np.stack([cohort.decode(mc["video_abs"], mc["indices"], 30.0)[i] for i in mc["indices"]])
        raw_r = np.stack([cohort.decode(mc2["video_abs"], mc2["indices"], 30.0)[i] for i in mc2["indices"]])
        exp_f = np.ascontiguousarray(
            cohort.transform(raw_f, {"crop": mc["crop"], "size": mc["size"]}, "bicubic")[:, :, ::-1]
        )
        exp_r = cohort.transform(raw_r, {"crop": mc2["crop"], "size": mc2["size"]}, "bicubic")[::-1]
        np.testing.assert_array_equal(render_media(mc), exp_f)
        np.testing.assert_array_equal(render_media(mc2), exp_r)

    def test_dataset_assistant_only_labels_and_vision_grids(self):
        recs = [
            self._sample("L3_c1_static_distance"),
            self._sample("L1_curtain_detection", lambda r: r["answer_token"] == "YES"),
            self._sample("L4c_elasticity_order"),
        ]
        ds = SFTDataset(recs, self.proc, max_seq_length=self.cfg["training"]["max_seq_length"])
        self.assertEqual(len(ds), 3)
        for i, r in enumerate(recs):
            item = ds[i]
            ids, lab = item["input_ids"], item["labels"]
            self.assertEqual(ids.shape, lab.shape)
            self.assertTrue(bool((item["attention_mask"] == 1).all()))
            sup = ids[lab != -100]
            text = self.proc.tokenizer.decode(sup)
            self.assertIn(f"ANSWER: {r['answer_token']}", text)
            self.assertNotIn("<|im_start|>", text)
            self.assertNotIn("<|vision_start|>", text)
            self.assertIn("</think>", text)
            plen = ids.numel() - sup.numel()
            prefix = self.proc.tokenizer.decode(ids[:plen])
            self.assertTrue(prefix.endswith(GENERATION_MARKER))
            self.assertEqual(item["meta"]["seq_len"], int(ids.numel()))
            self.assertEqual(item["meta"]["target_len"], int(sup.numel()))
            if r["media"][0]["kind"] == "image":
                self.assertIn("pixel_values", item)
                self.assertIn("image_grid_thw", item)
                self.assertEqual(item["image_grid_thw"].shape[0], 2)
            else:
                self.assertIn("pixel_values_videos", item)
                self.assertEqual(item["video_grid_thw"].shape[0], len(r["media"]))

    def test_collator_right_padding_and_mixed_vision_concat(self):
        recs = [
            self._sample("L3_c1_static_distance"),
            self._sample("L1_curtain_detection", lambda r: r["answer_token"] == "YES"),
        ]
        ds = SFTDataset(recs, self.proc)
        f = [ds[0], ds[1]]
        self.assertLess(f[0]["input_ids"].numel(), f[1]["input_ids"].numel())
        coll = SFTCollator(self.proc.tokenizer.pad_token_id, pad_to_multiple_of=16, keep_meta=True)
        batch = coll(f)
        l0, l1 = int(f[0]["input_ids"].numel()), int(f[1]["input_ids"].numel())
        bsz, width = batch["input_ids"].shape
        self.assertEqual(bsz, 2)
        self.assertEqual(width % 16, 0)
        self.assertEqual(width, ((max(l0, l1) + 15) // 16) * 16)
        self.assertEqual(int(batch["attention_mask"][0].sum()), l0)
        self.assertEqual(int(batch["attention_mask"][1].sum()), l1)
        self.assertTrue(bool((batch["labels"][0, l0:] == -100).all()))
        self.assertTrue(bool((batch["input_ids"][0, l0:] == self.proc.tokenizer.pad_token_id).all()))
        self.assertIn("pixel_values", batch)
        self.assertIn("pixel_values_videos", batch)
        self.assertEqual(batch["image_grid_thw"].shape[0], 2)
        self.assertEqual(batch["video_grid_thw"].shape[0], 1)
        self.assertEqual(len(batch["_meta"]), 2)
        clean = SFTCollator(self.proc.tokenizer.pad_token_id)(f)
        self.assertNotIn("_meta", clean)

    def test_max_seq_length_refuses_truncation(self):
        r = self._sample("L1_curtain_detection")
        ds = SFTDataset([r], self.proc, max_seq_length=256)
        with self.assertRaisesRegex(ValueError, "max_seq_length"):
            _ = ds[0]

    def test_make_sft_dataset_split_counts_and_pin(self):
        tr = make_sft_dataset(self.cfg, self.proc, role="train")
        ev = make_sft_dataset(self.cfg, self.proc, role="eval")
        self.assertEqual(len(tr), 1800)
        self.assertEqual(len(ev), 200)
        self.assertTrue(all(r["split"] == "train" for r in tr.records))
        bad = copy.deepcopy(self.cfg)
        bad["dataset"]["pilot_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sha256"):
            make_sft_dataset(bad, self.proc, role="train")


if __name__ == "__main__":
    unittest.main()
