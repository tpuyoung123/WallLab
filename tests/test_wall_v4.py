import unittest
from copy import deepcopy
from pathlib import Path

from tests import archived_config as config
from walllab.config.core import normalize
from walllab.evaluation.score import report
from walllab.inference.backend import parse_generated

ROOT = Path(__file__).resolve().parents[2]


class WallV4(unittest.TestCase):
    def setUp(self):
        self.cfg = config(Path(__file__).resolve().parents[1] / "configs/wall_ocp_mid_v4_20261226.yaml")

    def test_distinct_answers(self):
        for kind in ["mid", "key2"]:
            c = config(Path(__file__).resolve().parents[1] / f"configs/wall_ocp_{kind}_v4_20261226.yaml")
            for token in ["YES", "NO", "OCCLUDED"]:
                text = "EARLY_REBOUND: OCCLUDED\nLATE_PAD: NEAR\nANSWER: " + token
                self.assertEqual(parse_generated(c["answers"]["diagnostic"], text), (token, "parsed"))
                self.assertEqual(
                    parse_generated(c["answers"]["gen_yesno"], text)[0],
                    None if token == "OCCLUDED" else token,
                )
            self.assertNotIn("diagnostic", [x["within"] for x in c["statistics"]["contrasts"]])

    def test_bad_ternary_protocol(self):
        for mode in ("mapping", "regex", "partial", "pair"):
            cfg = deepcopy(self.cfg)
            if mode == "mapping":
                cfg["answers"]["diagnostic"]["maps_to"][2] = False
            if mode == "regex":
                cfg["answers"]["diagnostic"]["parse"] = cfg["answers"]["gen_yesno"]["parse"]
            if mode == "partial":
                cfg["views"]["B3_v2"]["hide_slots"] = [0, 8]
            if mode == "pair":
                cfg["groups"][1]["answers"] = ["diagnostic"]
            with self.assertRaises(ValueError):
                normalize(cfg)

    def test_hidden_answers(self):
        cfg = deepcopy(self.cfg)
        cfg["statistics"].update(draws=100, contrasts=[])
        for diag in [True, False]:
            name = "diagnostic" if diag else "gen_yesno"
            cond = dict(
                answer=name, view="B3_v2", task="diagnostic" if diag else "contact_single", template="t"
            )
            case = dict(
                condition=cond,
                id="sample",
                pair_id="p",
                copy=0,
                relation="gt",
                order="AB",
                truth="OCCLUDED" if diag else True,
                contact_truth=True,
                observation_truth=dict(EARLY_REBOUND="OCCLUDED", LATE_PAD="FAR"),
            )
            plan = dict(planned=1, eligible_pairs=1, cases=[case])
            for token in ("YES", "NO", "OCCLUDED", "INVALID"):
                text = "EARLY_REBOUND: OCCLUDED\nLATE_PAD: NEAR\nANSWER: " + token
                ans, status = parse_generated(cfg["answers"][name], text)
                row = dict(id="sample", text=text, answer=ans, status=status)
                item = report(cfg, plan, [row])["results"][0]
                self.assertEqual(item["correct"], int(token == ("OCCLUDED" if diag else "YES")))
                self.assertEqual(item["field_accuracy"], dict(EARLY_REBOUND=1, LATE_PAD=0))
                if not diag:
                    self.assertEqual(item["invalid_occluded_answers"], int(token == "OCCLUDED"))

    def test_paired_coverage_excludes_incomplete_scenes(self):
        cfg = deepcopy(self.cfg)
        cfg["statistics"].update(draws=100, contrasts=cfg["statistics"]["contrasts"][:1])
        cases, rows = [], []
        for pid in ("complete", "incomplete"):
            for view in ("M_mid_v2", "B3_v2"):
                for copy in (0, 1):
                    key = (pid, view, copy)
                    cond = dict(answer="gen_yesno", view=view, task="contact_single", template="forced_v4")
                    cases.append(
                        dict(
                            id=key,
                            condition=cond,
                            pair_id=pid,
                            copy=copy,
                            relation="gt",
                            order="AB",
                            truth=bool(copy),
                            observation_truth={"LATE_PAD": "FAR"},
                        )
                    )
                    token = "YES" if copy else "NO"
                    if view == "B3_v2":
                        token = "NO" if copy else "YES"
                        if pid == "incomplete" and copy:
                            token = "OCCLUDED"
                    text = "ANSWER: " + token
                    ans, status = parse_generated(cfg["answers"]["gen_yesno"], text)
                    rows.append(dict(id=key, text=text, answer=ans, status=status))
        plan = dict(planned=len(cases), eligible_pairs=2, cases=cases)
        comparison = report(cfg, plan, rows)["paired_contrasts"][0]
        self.assertEqual(comparison["complete_pairs"], 1)
        self.assertEqual(comparison["reference_minus_level_complete"]["mean"], 1)
