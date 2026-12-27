"""Acceptance and contract tests for the redesigned L0-L7 + 4-arm assistance protocol."""

import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import walllab.evaluation.score as score
from walllab.config.core import config, digest, file_sha, read
from walllab.inference.backend import parse_generated
from walllab.protocols.hierarchy import ARMS, DIST, EARLY, NAME, ZONES, specification, validate

ROOT = Path(__file__).resolve().parents[2]


class WallLayersV6Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg_path = Path(__file__).resolve().parents[1] / "configs/wall_layers_v6.yaml"
        cls.cfg = config(cls.cfg_path)

    def test_config_matches_frozen_spec_and_rejects_drift(self):
        self.assertEqual(self.cfg["protocol"], NAME)
        self.assertEqual(self.cfg, specification(legacy=True))
        cohort_path = Path(__file__).resolve().parents[1] / self.cfg["dataset"]["cohort"]
        self.assertEqual(file_sha(cohort_path), self.cfg["dataset"]["sha256"])
        self.assertNotIn("adapter", self.cfg["models"]["qwen3_4b_instruct"])
        # Four ground-truth assistance arms must form the 2x2 (early x pad) factorial.
        self.assertEqual(
            self.cfg["assistance"]["arms"],
            {
                "A": ["model", "model"],
                "B": ["sim", "model"],
                "C": ["model", "sim"],
                "D": ["sim", "sim"],
            },
        )
        tampered = deepcopy(self.cfg)
        tampered["sampling"]["gap_counts"] = [0, 8]
        with self.assertRaises(ValueError):
            validate(tampered)

    def test_physical_prompt_and_legacy_isolation(self):
        current = config(self.cfg_path.with_name("wall_layers_v6_physical.yaml"))
        self.assertEqual(current, specification())
        expected = deepcopy(self.cfg)
        expected["run_id"] = "wall_layers_v6_physical"
        expected["prompts"]["L6"] = current["prompts"]["L6"]
        self.assertEqual(current, expected)
        for d in DIST:
            for lo, hi in ZONES.values():
                q = current["prompts"]["L6"].format(distance=d, lo=lo, hi=hi)
                self.assertIn(f"wall is {d} m", q)
                self.assertIn(f"from {lo} to {hi} m", q)
                self.assertIn(f"source frame {EARLY[-1]}", q)
                self.assertIn("same horizontal speed", q)
                self.assertNotRegex(q, r"launch position|same speed|seconds after")
        expected["prompts"]["L6"] = self.cfg["prompts"]["L6"]
        with self.assertRaises(ValueError):
            validate(expected)

    def test_parsers_cover_all_answer_spaces(self):
        cases = {
            "dot": [("LEFT", "LEFT"), ("ANSWER: SAME.", "SAME"), ("HIDDEN", "HIDDEN"), ("LEFT RIGHT", None)],
            "mask": [("NONE", "NONE"), ("MIDDLE", "MIDDLE"), ("PREFIX", "PREFIX"), ("OCCLUDED", None)],
            "distance": [
                ("0.0", "0.0"),
                ("1.7", "1.7"),
                ("ANSWER: 4.0.", "4.0"),
                ("4.1", None),
                ("OCCLUDED", None),
            ],
            "pad": [("NEAR", "NEAR"), ("FAR", "FAR"), ("OCCLUDED", None)],
            "motion": [("APPROACH", "APPROACH"), ("AWAY", "AWAY"), ("TURN", "TURN"), ("LEFT", None)],
            "faster": [("A", "A"), ("B", "B"), ("SAME", None)],
            "recall": [("2.3", "2.3"), ("OCCLUDED", "OCCLUDED"), ("4.5", None)],
            "binary": [("YES", "YES"), ("ANSWER: NO.", "NO"), ("OCCLUDED", None)],
        }
        for name, pairs in cases.items():
            spec = self.cfg["answers"][name]
            for text, expected in pairs:
                got, _ = parse_generated(spec, text)
                self.assertEqual(got, expected, f"{name}: {text!r}")

    def test_accepted_plan_preflight_and_mock_replay(self):
        run_dir = ROOT / "outputs/wall_layers_v6/accepted/wall_layers_v6"
        if not (run_dir / "plan.json").exists():
            self.skipTest("accepted wall_layers_v6 plan not yet generated")
        resolved = read(run_dir / "config.resolved.json")
        plan = read(run_dir / "plan.json")
        pre = read(run_dir / "processor_preflight.json")
        run = read(run_dir / "run.json")

        self.assertEqual(resolved, self.cfg)
        self.assertEqual(plan["config_sha256"], digest(self.cfg))
        self.assertEqual(run["plan_sha256"], digest(plan))
        self.assertEqual(run["processor_sha256"], digest(pre))
        self.assertEqual(plan["eligible_pairs"], 45)
        self.assertEqual(plan["planned"], 2467)
        self.assertEqual(len(plan["cases"]), 2467)
        self.assertEqual(len(pre), 2467)
        self.assertEqual(len(plan["links"]), 90)
        self.assertEqual(len(plan["table"]), len(DIST) * len(ZONES))

        # Exact expected per-(task, view) counts.
        expected_counts = {
            ("L0", "AB"): 45,
            ("L0", "BA"): 45,
            ("L0", "same"): 45,
            ("L0", "mirror"): 45,
            ("L0", "mirror_BA"): 45,
            ("L0", "same_mirror"): 45,
            ("L0", "gray"): 45,
            ("L1", "B0"): 90,
            ("L1", "M_mid"): 90,
            ("L1", "B3"): 90,
            ("L2_object", "static"): 90,
            ("L2_pad", "final"): 90,
            ("L3", "pre"): 90,
            ("L3", "pre_mirror"): 90,
            ("L3", "reverse"): 90,
            ("L3", "reverse_mirror"): 90,
            ("L3", "post"): 90,
            ("L3", "post_mirror"): 90,
            ("L3", "turn"): 90,
            ("L3", "turn_mirror"): 90,
            ("L4", "early"): 90,
            ("L4_speed", "AB"): 45,
            ("L4_speed", "BA"): 45,
            ("L5", "B0"): 90,
            ("L5", "M_mid"): 90,
            ("L5", "B3"): 90,
            ("L5", "gap0"): 90,
            ("L5", "gap24"): 90,
            ("L6", "decision"): 82,
            ("L7", "B0"): 90,
            ("L7", "M_mid"): 90,
            ("L7", "B3"): 90,
        }
        got_counts = Counter((c["condition"]["task"], c["condition"]["view"]) for c in plan["cases"])
        self.assertEqual(dict(got_counts), expected_counts)

        # Shared media alignment across L1/L5/L7 for B0, M_mid, B3, and fixed early+late indices across L5 gaps.
        by_key = {}
        for c in plan["cases"]:
            self.assertNotIn("{", c["input"]["prompt"])
            self.assertNotIn("}", c["input"]["prompt"])
            by_key[(c["condition"]["task"], c["condition"]["view"], c["pair_id"], c["copy"])] = c
        for link in plan["links"]:
            pid, cp = link["pair_id"], link["copy"]
            for v in ("B0", "M_mid", "B3"):
                shas = {by_key[(t, v, pid, cp)]["input"]["media"][0]["sha"] for t in ("L1", "L5", "L7")}
                self.assertEqual(len(shas), 1, f"media mismatch across L1/L5/L7 for {pid} c{cp} {v}")
            ix_gap0 = by_key[("L5", "gap0", pid, cp)]["input"]["media"][0]["indices"]
            ix_mid = by_key[("L5", "M_mid", pid, cp)]["input"]["media"][0]["indices"]
            ix_gap24 = by_key[("L5", "gap24", pid, cp)]["input"]["media"][0]["indices"]
            self.assertEqual(ix_gap0[:16], EARLY)
            self.assertEqual(ix_mid[:16], EARLY)
            self.assertEqual(ix_gap24[:16], EARLY)
            self.assertEqual(ix_gap0[-8:], ix_mid[-8:])
            self.assertEqual(ix_gap24[-8:], ix_mid[-8:])
            self.assertEqual((len(ix_gap0), len(ix_mid), len(ix_gap24)), (24, 32, 48))

        # Mock scoring verification across key regimes (oracle, L5 failure, L2_pad failure, all unparsed).
        def synth(mode):
            rows = []
            for c in plan["cases"]:
                t = c["condition"]["task"]
                if mode == "all_unparsed":
                    pred, text = None, "cannot tell"
                elif mode == "l5_missing" and t == "L5":
                    pred, text = "OCCLUDED", "OCCLUDED"
                elif mode == "pad_wrong" and t == "L2_pad":
                    pred = "FAR" if c["truth"] == "NEAR" else "NEAR"
                    text = pred
                else:
                    if t == "L6":
                        a_str, pad_str = c["copy"].split("/")
                        pred = "YES" if ((float(a_str) >= 1.7) == (pad_str == "FAR")) else "NO"
                    elif isinstance(c["truth"], bool):
                        pred = "YES" if c["truth"] else "NO"
                    else:
                        pred = str(c["truth"])
                    text = pred
                rows.append(
                    dict(
                        id=c["id"],
                        input_id=pre[c["id"]]["input_id"],
                        text=text,
                        answer=pred,
                        status="parsed" if pred else "unparsed",
                        new_tokens=2,
                    )
                )
            return rows

        rep_oracle = score.report(self.cfg, plan, synth("oracle"))
        ref = rep_oracle["layers"]["assistance"]["reference"]
        self.assertEqual(ref["midpoint_rule_correct"], 72)
        self.assertEqual(ref["empirical_lookup_upper_correct"], 80)
        self.assertEqual(ref["continuous"]["pair_rank_correct"], 42)
        self.assertEqual(ref["continuous"]["best_single_threshold_correct"], 74)
        self.assertEqual(ref["continuous"]["per_pad_threshold_correct"], 77)
        for arm in ARMS:
            self.assertEqual(rep_oracle["layers"]["assistance"]["arms"][arm]["correct"], 72)
            self.assertEqual(rep_oracle["layers"]["assistance"]["arms"][arm]["missing_inputs"], 0)
        self.assertEqual(rep_oracle["layers"]["real_motion_macro"], 1.0)
        self.assertEqual(rep_oracle["layers"]["reverse_motion_accuracy"], 1.0)
        self.assertIn("L5/gap24-L5/gap0", rep_oracle["layers"]["distance_within_20cm_contrasts"])

        # L5 reporting OCCLUDED on M_mid must fail A and C without imputing truth, while B and D stay intact.
        rep_l5 = score.report(self.cfg, plan, synth("l5_missing"))
        arms_l5 = rep_l5["layers"]["assistance"]["arms"]
        self.assertEqual((arms_l5["A"]["covered"], arms_l5["A"]["missing_inputs"]), (0, 90))
        self.assertEqual((arms_l5["C"]["covered"], arms_l5["C"]["missing_inputs"]), (0, 90))
        self.assertEqual((arms_l5["B"]["correct"], arms_l5["D"]["correct"]), (72, 72))

        # Inverted L2_pad must drop A and B to 18/90 (90-72) while C and D (with GT pad) stay at 72/90.
        rep_pad = score.report(self.cfg, plan, synth("pad_wrong"))
        arms_pad = rep_pad["layers"]["assistance"]["arms"]
        self.assertEqual((arms_pad["A"]["correct"], arms_pad["B"]["correct"]), (18, 18))
        self.assertEqual((arms_pad["C"]["correct"], arms_pad["D"]["correct"]), (72, 72))

        # All unparsed: D still queries L6 (unparsed -> 0 covered), A/B/C all 0.
        rep_none = score.report(self.cfg, plan, synth("all_unparsed"))
        for arm in ARMS:
            self.assertEqual(rep_none["layers"]["assistance"]["arms"][arm]["correct"], 0)


if __name__ == "__main__":
    unittest.main()
