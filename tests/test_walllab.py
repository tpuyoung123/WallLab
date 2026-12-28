import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from tests import archived_config as config
from walllab.config.core import read
from walllab.evaluation.plan import question
from walllab.evaluation.score import check_rows, summarize

REPO = Path(__file__).resolve().parents[2]
HOME = Path(__file__).resolve().parents[1]


def original_plan(name):
    from walllab.evaluation.plan import legacy_plan

    path = HOME / "outputs" / name / "plan.json"
    if path.is_file():
        return read(path)
    return legacy_plan(config(HOME / "configs" / f"{name}.yaml"), HOME)[0]


class TestWallLab(unittest.TestCase):
    def test_v5_transfer(self):
        from walllab.inference.backend import parse_generated
        from walllab.protocols.hierarchy import validate
        from walllab.protocols.transfer import PREFIX

        for name, n in [("Wall45", 45), ("readout", 96)]:
            c = config(HOME / "configs" / f"{PREFIX}{name}.yaml")
            self.assertEqual(c["dataset"]["expected_pairs"], n)
            self.assertEqual(set(c["models"]), {"base", "v4e1", "v5"})
            self.assertTrue(c["models"]["v5"]["adapter"].endswith("epoch_2"))
            self.assertEqual(c["hide_from"], {"B0": None, "M_mid": 16, "B3": 0})
            self.assertEqual(parse_generated(c["answers"]["autonomous"], "YES")[0], "YES")
            fmt = "EARLY_REBOUND: OCCLUDED\nLATE_PAD: FAR\nANSWER: "
            self.assertEqual(parse_generated(c["answers"]["qualitative"], fmt + "NO")[0], "NO")
            self.assertIsNone(parse_generated(c["answers"]["qualitative"], fmt + "OCCLUDED")[0])
            changed = deepcopy(c)
            changed["prompts"]["qualitative"] += " Rule override."
            with self.assertRaises(ValueError):
                validate(changed)

    def test_e81_followup(self):
        import walllab.protocols.staged as sp
        from walllab.inference.backend import parse_generated
        from walllab.protocols.hierarchy import validate

        for pool in ["wall", "transfer"]:
            for m in ["base", "adapt"]:
                c = config(HOME / "configs" / ("wall_split81_" + pool + "_" + m + ".yaml"))
                p = c["prompts"]
                self.assertEqual(
                    p["E5R"].replace(sp.e.RULE + "\n", ""), sp.e.specification(m)["prompts"]["E5"]
                )
                self.assertNotIn("ANSWER", p["Read"])
                self.assertNotIn(sp.e.RULE, p["Decide"])
                self.assertIn(sp.e.RULE, p["DecideR"])
                self.assertEqual(len(set(p["Decide"].format(early=a, pad=b) for a, b in sp.PAIRS)), 6)
                for a, b in sp.PAIRS:
                    text = f"EARLY_REBOUND: {a}\nLATE_PAD: {b}"
                    self.assertEqual(parse_generated(c["answers"]["read"], text)[0], b)
                    self.assertIsNone(parse_generated(c["answers"]["read"], text + "\nANSWER: NO")[0])
                c["prompts"]["Read"] += " hint"
                with self.assertRaises(ValueError):
                    validate(c)

    def test_e81_protocol(self):
        import numpy as np

        from walllab.inference.backend import parse_generated
        from walllab.protocols.hierarchy import validate
        from walllab.protocols.presentation import COMMON, RULE, grids, specification

        for m in ["base", "adapt"]:
            c = config(HOME / "configs" / ("wall_e81_" + m + ".yaml"))
            self.assertEqual(c, specification(m))
            self.assertEqual(len(c["prompts"]), 6)
            self.assertEqual([k for k, v in c["prompts"].items() if RULE in v], ["E3"])
            for prompt in c["prompts"].values():
                self.assertIn(COMMON, prompt)
            direct, structured = c["answers"]["direct"], c["answers"]["structured"]
            text = "EARLY_REBOUND: OCCLUDED\nLATE_PAD: FAR\nANSWER: NO"
            self.assertEqual(parse_generated(structured, text)[0], "NO")
            self.assertIsNone(parse_generated(direct, text)[0])
            self.assertIsNone(parse_generated(structured, "YES")[0])
            self.assertEqual(parse_generated(direct, "YES")[0], "YES")
            c["prompts"]["E1"] += " additional hint"
            with self.assertRaises(ValueError):
                validate(c)
        arr = np.broadcast_to(np.arange(32, dtype=np.uint8)[:, None, None, None], (32, 256, 256, 3)).copy()
        sheets = grids(arr, list(range(32)), 16)
        self.assertEqual(sheets.shape, (2, 1024, 1024, 3))
        for i, t in enumerate(sheets.reshape(4, 512, 1024, 3)):
            self.assertEqual(t[100::256, 100::256, 0].ravel().tolist(), list(range(i * 8, i * 8 + 8)))

    def test_window_distance_contract(self):
        from walllab.inference.backend import parse_generated
        from walllab.protocols.distance import DISTANCES, rule, specification
        from walllab.protocols.hierarchy import validate

        for model in ("base", "adapt"):
            cfg = config(HOME / "configs" / ("wall_distance_3_" + model + ".yaml"))
            self.assertEqual(cfg, specification(model))
            for task, answer in [("L4", "distance"), ("L5", "recall")]:
                self.assertIn("0.0 to 5.0,", cfg["prompts"][task])
                self.assertEqual(parse_generated(cfg["answers"][answer], "4.9")[0], "4.9")
                self.assertIsNone(parse_generated(cfg["answers"][answer], "5.1")[0])
            cfg["assistance"]["threshold_m"] = 2.0
            with self.assertRaises(ValueError):
                validate(cfg)
        self.assertTrue(rule("1.6", "NEAR"))
        self.assertTrue(rule("1.7", "FAR"))
        self.assertFalse(rule("1.7", "NEAR"))
        self.assertIsNone(rule("OCCLUDED", "FAR"))
        self.assertIsNone(rule("1.5", None))
        for x in DISTANCES:
            self.assertNotEqual(rule(x, "NEAR"), rule(x, "FAR"))

    def test_bad_yaml(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.yaml"
            p.write_text("version: 1\nversion: 1\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                config(p)

    def test_adapter_model_contract(self):
        import struct
        import tempfile
        from copy import deepcopy

        from walllab.config.core import digest, normalize
        from walllab.inference.backend import model_receipt

        cfg = deepcopy(config(HOME / "configs/wall_ocp_think45_sampling4096_20261220.yaml"))
        cfg["models"]["think4"]["adapter"] = (
            "../outputs/training_v1/runs/wall_stage1_pilot_lora_20261222/checkpoints/epoch_1"
        )
        normalize(cfg)
        bad = deepcopy(cfg)
        bad["models"]["think4"]["adapter"] = "/abs/adapter"
        with self.assertRaises(ValueError):
            normalize(bad)
        bad = deepcopy(cfg)
        bad["models"]["think4"]["adapter"] = ""
        with self.assertRaises(ValueError):
            normalize(bad)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            adir = Path(td) / "adapter"
            base.mkdir()
            adir.mkdir()
            (base / "config.json").write_text("{}")
            (base / "model.safetensors").write_bytes(struct.pack("<Q", 2) + b"{}")
            (adir / "adapter_config.json").write_text('{"r":16}')
            (adir / "adapter_model.safetensors").write_bytes(b"fake-adapter")
            r0 = model_receipt(base)
            r1 = model_receipt(base, adir)
            self.assertEqual(set(r0), {"path", "file_sha256"})
            self.assertIn("adapter_config.json", r1["adapter_file_sha256"])
            self.assertIn("adapter_model.safetensors", r1["adapter_file_sha256"])
            self.assertEqual(r1["file_sha256"], r0["file_sha256"])
            self.assertNotEqual(digest(r0), digest(r1))
            with self.assertRaises(ValueError):
                model_receipt(base, Path(td) / "missing")

    def test_configs(self):
        for p in (HOME / "configs").glob("*.yaml"):
            cfg = config(p)
            if cfg.get("protocol") == "wall_layers_v6":
                self.assertTrue(cfg["prompts"] and cfg["assistance"]["arms"])
            else:
                self.assertTrue(cfg["groups"] if cfg["version"] == 3 else cfg["arms"])

    def test_question_does_not_embed_truth(self):
        self.assertEqual(
            question("ratio", 0.333, "positive", 0.2, True)[0],
            question("ratio", 0.333, "positive", 0.4, True)[0],
        )
        self.assertFalse(question("ratio", 0.333, "positive", 0.2, True)[1])
        self.assertTrue(question("ratio", 0.333, "negative", 0.2, True)[1])
        self.assertIsNone(question("ratio_unlabeled", 0.333, "negative", 0.2, False)[1])

    def test_scorer(self):
        p = dict(
            planned=2,
            eligible_pairs=1,
            cases=[
                dict(id="a", arm="A", threshold=None, pair_id="p", copy=0, polarity="positive", truth=True),
                dict(id="b", arm="A", threshold=None, pair_id="p", copy=0, polarity="negative", truth=False),
            ],
        )
        y = dict(id="a", logp_yes=-1, logp_no=-3, margin=2, choice="YES")
        n = dict(id="b", logp_yes=-3, logp_no=-1, margin=-2, choice="NO")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_rows(p, [y, y])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check_rows(p, [y])
        with self.assertRaisesRegex(ValueError, "scores"):
            check_rows(p, [dict(y, choice="tie"), n])
        r = summarize(dict(statistics=dict(draws=100, seed=3)), p, [y, n])
        self.assertEqual(r["arms"][0]["both_wordings_correct"], 1)
        self.assertEqual(r["arms"][0]["polarity_balanced_accuracy"]["mean"], 1)

    def test_frozen_original_parity(self):
        p = original_plan("wall_4b_original")
        other = original_plan("wall_8b_original")
        self.assertEqual(p["cases"], other["cases"])
        self.assertEqual((p["eligible_pairs"], p["planned"]), (12, 384))
        base = HOME.parent / "test_results/wall_single_video_physical_questions"

        def key(r):
            return tuple(r[k] for k in ("pair_id", "copy", "arm", "threshold", "polarity"))

        old = {
            key(row): row
            for line in (base / "predictions.jsonl").read_text().splitlines()
            if (row := json.loads(line))
        }
        rows = []
        for x in p["cases"]:
            y = old[key(x)]
            self.assertEqual(x["prompt"], y["prompt_question"] + " Answer only YES or NO.")
            self.assertIs(x["truth"], y["truth"])
            if (o := x["observation"]) is None:
                self.assertIsNone(y["video_sha256"])
            else:
                self.assertEqual(o["source_indices"], y["origin_indices"])
                self.assertEqual(o["local_indices"], y["clip_indices"])
                self.assertEqual(o["time_tags"], y["tags"])
                self.assertEqual(o["rgb_sha256"], y["video_sha256"])
            rows.append(
                dict(
                    id=x["id"],
                    logp_yes=y["logp_YES"],
                    logp_no=y["logp_NO"],
                    margin=y["margin"],
                    choice=y["choice"],
                )
            )
        r = summarize(config(HOME / "configs/wall_4b_original.yaml"), p, rows)
        hist = read(base / "results.json")
        for a in r["arms"]:
            if a["arm"] == "ratio_pre":
                continue
            b = hist["summaries"][a["arm"]]
            if a["arm"] == "ratio_short":
                if a["threshold"] != 0.333:
                    continue
                b = b["core_threshold"]
            self.assertAlmostEqual(
                a["polarity_balanced_accuracy"]["mean"], b["polarity_balanced_correct"]["mean"]
            )
            self.assertEqual(a["both_wordings_correct"], b["both_verbal_correct"])

    def test_sampling_parity(self):
        p = original_plan("wall_4b_12_vs_24")
        self.assertEqual((p["eligible_pairs"], p["planned"], len(p["excluded"])), (11, 352, 1))
        old = read(
            HOME.parent / "outputs/wall_single_video_physical_questions/fourb_24frame_20261214/preflight.json"
        )
        cohort = {x["pair_id"]: x for x in old["pairs"] if x["eligible"]}
        for x in p["cases"]:
            w = int(x["arm"][-2:])
            i = x["copy"]
            ref = cohort[x["pair_id"]]
            self.assertEqual(x["observation"]["source_indices"], ref[f"frames{w}"])
            self.assertEqual(x["observation"]["rgb_sha256"], ref["clips"][i][f"sha_{w}"])


class Unified(unittest.TestCase):
    def setUp(self):
        self.cfg = config(HOME / "configs/wall_resolution_v3.yaml")

    def test_validation(self):
        from walllab.config.core import normalize

        for change in ("duplicate", "crop", "unknown", "truth", "tokens"):
            c = deepcopy(self.cfg)
            if change == "duplicate":
                c["groups"].append(c["groups"][0])
            if change == "crop":
                c["views"]["roi256"]["crop"] = [-1, 1, 12, 12]
            if change == "unknown":
                c["groups"][0]["typo"] = True
            if change == "truth":
                c["prompts"]["templates"]["now"] = "{value}"
            if change == "tokens":
                c["answers"]["binary"]["tokens"] = ["A", "A"]
            with self.assertRaises(ValueError):
                normalize(c)

    def test_transform(self):
        import numpy as np

        from walllab.data.cohort import transform

        x = np.zeros((12, 256, 256, 3), dtype=np.uint8)
        x[:, :128, 96:224] = 123
        for name, v in self.cfg["views"].items():
            y = transform(x, v, "bicubic")
            self.assertEqual(y.shape, (12, *v["size"], 3))
            if v["crop"]:
                self.assertTrue(np.all(y == 123))

    def test_static_geometry(self):
        from walllab.config.core import normalize
        from walllab.data.cohort import layout_pairs

        c = config(HOME / "configs/wall_relative.yaml")
        s = c["scenes"]["studio"]
        layout = c["dataset"]["layouts"][0]
        pairs = layout_pairs(s, layout, {})
        for side in ("left", "right"):
            for a, b in s["counterfactuals"]:
                x, y = pairs[side][a], pairs[side][b]
                self.assertLess(x["delta"] * y["delta"], 0)
                self.assertEqual(
                    [m["object_mask"] for m in x["clips"]], [m["object_mask"] for m in y["clips"]]
                )
            self.assertEqual(pairs[side]["matched"]["wall_delta"], 0)
            self.assertEqual(pairs[side]["wall_near"]["object_delta"], 0)
            self.assertGreater(
                pairs[side]["conflict"]["wall_delta"] * pairs[side]["congruent"]["wall_delta"], 0
            )
        for field in ("wall_x", "object_x"):
            bad = deepcopy(layout)
            bad["conditions"]["conflict"][field][0] += 5
            with self.assertRaises(ValueError):
                layout_pairs(s, bad, {})
        c["dataset"]["layouts"][1] = layout
        with self.assertRaises(ValueError):
            normalize(c)

    def test_counterfactual_metrics(self):
        from walllab.evaluation.score import relative_summary

        cfg = config(HOME / "configs/wall_relative.yaml")
        s = cfg["scenes"]["studio"]
        s["roles"] = {"before": "fixed_wall", "after": "conflict"}
        s["counterfactuals"] = [["before", "after"]]
        cases = []
        rows = []
        for v in s["roles"]:
            for order in ("AB", "BA"):
                key = len(cases)
                truth = (v == "before") == (order == "BA")
                cases.append(
                    dict(
                        id=key,
                        condition=dict(model="a", view="x", side="right", template="q", variant=v),
                        pair_id="p",
                        relation="gt",
                        order=order,
                        maps_to=[False, True],
                        epsilon=0,
                        truth=truth,
                    )
                )
                rows.append(dict(id=key, margin=1 if truth else -1))
        plan = dict(cases=cases, audit=dict(p=dict(right={v: dict(object_rule=-1) for v in s["roles"]})))

        def counts():
            r = relative_summary(cfg, plan, rows, lambda a: dict(mean=float(a.mean())))
            return r["counterfactuals"]["before__after"]["a"]

        self.assertEqual(counts()["wrong_switch"]["count"], 2)
        self.assertEqual(counts()["both_correct"]["count"], 0)
        rows[0]["margin"] = 0
        self.assertEqual(counts()["switch"]["count"], 1)
        self.assertEqual(counts()["any_tie"]["count"], 1)

    def test_scene_contract(self):
        from walllab.config.core import normalize

        cfg = config(HOME / "configs/wall_side512.yaml")
        for bad in ["scale", "color", "resolution", "crop", "scene"]:
            c = deepcopy(cfg)
            scene = c["scenes"]["east"]
            view = c["views"]["east_ab_t66"]
            if bad == "scale":
                scene["camera"]["pixels_per_meter"] = 0
            if bad == "color":
                scene["target_color"] = [265, -1, 0]
            if bad == "resolution":
                scene["resolution"] = [256, 256]
            if bad == "crop":
                view["crop"] = [0, 0, 128, 128]
            if bad == "scene":
                view["scene"] = "unknown"
            with self.assertRaises(ValueError):
                normalize(c)

    def test_camera_and_native_reprojection(self):
        import numpy as np

        from walllab.data.cohort import camera_axes, native, render_mesh

        cfg = config(HOME / "configs/wall_side512.yaml")
        clip = read(HOME / cfg["dataset"]["cohort"])["pairs"][1]["clips"][0]
        src = native((HOME / cfg["dataset"]["root"]).resolve(), clip)
        left, right = [cfg["scenes"][k] for k in ("west", "east")]
        for angle in [0, 30, 90, 180]:
            axes = camera_axes(dict(left["camera"], yaw_deg=angle, elevation_deg=15))
            np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)
        a, ma = render_mesh(src, clip["impact"] + 90, left)
        b, mb = render_mesh(src, clip["impact"] + 90, right)
        self.assertEqual(a.shape, (512, 512, 3))
        self.assertEqual(a.dtype, np.uint8)
        self.assertAlmostEqual(ma["centroid_px"][0] + mb["centroid_px"][0], 511, places=5)
        self.assertEqual(ma["target"]["vertices_sha256"], mb["target"]["vertices_sha256"])
        self.assertLess(ma["wall_x"], ma["centroid_px"][0])
        self.assertGreater(mb["wall_x"], mb["centroid_px"][0])
        self.assertGreater(mb["horizontal_gap_px"], 0)
        with self.assertRaisesRegex(ValueError, "clips target"):
            render_mesh(src, clip["impact"] + 90, dict(left, camera=dict(left["camera"], center=[20, 0, 0])))

    def test_triangle_depth(self):
        import numpy as np

        from walllab.data.cohort import raster_object

        rgb = np.zeros((8, 8, 3), np.uint8)
        depth = np.full((8, 8), np.inf)
        owner = np.zeros((8, 8), np.uint8)
        for identity, z in [(1, 2.0), (2, 1.0), (3, 3.0)]:
            verts = np.array([[0.0, 0.0, z], [6.0, 0.0, z], [0.0, 6.0, z]])
            raster_object(
                rgb,
                depth,
                owner,
                verts,
                np.array([[0, 1, 2]]),
                [200, 20, 10],
                np.array([0, 0, -1]),
                1.0,
                identity,
            )
        self.assertEqual(owner[1, 1], 2)
        self.assertEqual(owner[7, 7], 0)

    def test_horizontal_marker(self):
        import numpy as np

        from walllab.data.cohort import horizontal_marker

        for x in (23.57, 160.13, 160.48):
            m = 255 - horizontal_marker(x, 12)[:, :, 0]
            self.assertAlmostEqual(np.average(np.arange(256), weights=m.sum(0)), x, delta=0.003)
            self.assertEqual(np.average(np.arange(256), weights=m.sum(1)), 128.0)
        with self.assertRaises(ValueError):
            horizontal_marker(5, 12)

    def test_model_input_boundary(self):
        from walllab.evaluation.plan import build_input

        c = dict(pair_id="forbidden", truth=False, input=dict(media=[], prompt="ok"))
        self.assertEqual(build_input(c, {}), c["input"])

    def test_order_balance(self):
        from walllab.evaluation.score import report

        conditions = dict(task="any", view="a", answer="letters", template="tpl", model="m")
        cases = []
        scores = []
        for scene in range(3):
            for order in ["AB", "BA"]:
                for rel in ["gt", "lt"]:
                    truth = (order == "AB") == (rel == "gt")
                    i = len(cases)
                    cases.append(
                        dict(
                            condition=conditions,
                            order=order,
                            relation=rel,
                            copy=None,
                            pair_id=scene,
                            id=i,
                            input=dict(tokens=["A", "B"]),
                            maps_to=[False, True],
                            epsilon=0,
                            truth=truth,
                        )
                    )
                    scores.append(dict(id=i, margin=4 + (-1 if truth else 1)))
        cfg = dict(statistics=dict(draws=100, seed=10))
        plan = dict(eligible_pairs=3, cases=cases, planned=len(cases))
        r = report(cfg, plan, scores)["results"][0]
        self.assertEqual((r["correct"], r["both_correct"], r["aligned_margin"]["mean"]), (6, 0, 1.0))
        with self.assertRaises(ValueError):
            report(cfg, plan, scores[:-1] + [scores[0]])

    def test_legacy_replay(self):
        from walllab.evaluation.runner import replay

        d = HOME.parent / "test_results/wall_eval_yaml/wall_p5_resolution_20261215_01"
        self.assertEqual(replay(d), read(d / "metrics.json"))

    def test_two_frame_alignment(self):
        from walllab.evaluation.plan import compile_plan
        from walllab.evaluation.score import report

        cfg = config(HOME / "configs/wall_two_stills_v3.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual(plan["planned"], 216)
        scores = []
        for template, folder in [
            ("binary", "wall_two_frame_distance_20261214"),
            ("direct", "wall_two_frame_direct_choice_20261214"),
        ]:
            base = HOME.parent / "test_results/wall_eval_yaml" / folder
            original = read(base / "plan.json")
            index = {
                (c["pair_id"], c["copy"], tuple(c["rgb_sha256"]), c["prompt"]): c for c in original["cases"]
            }
            for model in ["4B", "8B"]:
                rows = {
                    r["case_id"]: r
                    for r in map(json.loads, (base / f"predictions_{model}.jsonl").read_text().splitlines())
                }
                for c in plan["cases"]:
                    if c["condition"]["template"] != template or c["condition"]["model"] != "q" + model[0]:
                        continue
                    inp = c["input"]
                    old = index[c["pair_id"], c["copy"], tuple(m["sha"] for m in inp["media"]), inp["prompt"]]
                    self.assertEqual(old["source_indices"], [m["indices"][0] for m in inp["media"]])
                    self.assertEqual(
                        c["truth"], old["truth"] if template == "binary" else old["correct"] == "2"
                    )
                    r = rows.pop(old["case_id"])
                    scores.append(
                        dict(
                            id=c["id"],
                            margin=r["margin"] if template == "binary" else r["logp_1"] - r["logp_2"],
                        )
                    )
                self.assertFalse(rows)
        self.assertEqual(sorted(x["correct"] for x in report(cfg, plan, scores)["results"]), [18, 19, 35, 40])

    def test_crop_schedule(self):
        from walllab.config.core import normalize
        from walllab.data.cohort import crop_schedule, native, render, view_crop

        cfg = config(HOME / "configs/wall_c1_roi_20261220.yaml")
        for change in ("both", "prefix", "scene"):
            c = deepcopy(cfg)
            v = c["views"]["roi256_t66"]
            if change == "both":
                v["crop"] = [0, 0, 128, 128]
            if change == "prefix":
                v["crop_schedule"] = "other/crops/x.json"
            if change == "scene":
                v["scene"] = "east"
            with self.assertRaises(ValueError):
                normalize(c)
        crops = crop_schedule("configs/crops/wall18_c1_t66_roi.json")
        cohort = read(HOME / cfg["dataset"]["cohort"])["pairs"]
        self.assertEqual(set(crops), {p["pair_id"] for p in cohort})
        pair = cohort[0]
        src = native((HOME / cfg["dataset"]["root"]).resolve(), pair["clips"][0])
        src["pair_id"] = pair["pair_id"]
        view = cfg["views"]["roi256_t66"]
        self.assertEqual(view_crop(src, view), crops[pair["pair_id"]])
        rgb, meta = render(src, cfg["sampling"]["t66"], view, "bicubic")
        self.assertEqual((rgb.shape, rgb.dtype), ((1, 256, 256, 3), "uint8"))
        self.assertEqual(meta["indices"], [pair["clips"][0]["impact"] + 66])
        full, _ = render(src, cfg["sampling"]["t66"], cfg["views"]["full_t66"], "bicubic")
        self.assertFalse((rgb == full).all())

    def test_generate_answer_contract(self):
        from walllab.config.core import normalize

        cfg = config(HOME / "configs/wall_ocp_think45_v3_20261220.yaml")
        self.assertEqual(cfg["answers"]["gen_yesno"]["scoring"], "generate")
        for change in ("parse", "group", "maxnew", "batch"):
            c = deepcopy(cfg)
            a = c["answers"]["gen_yesno"]
            if change == "parse":
                a["parse"] = "ANSWER: (YES|NO"
            if change == "group":
                a["parse"] = r"ANSWER: YES|NO"
            if change == "maxnew":
                a["max_new_tokens"] = 0
            if change == "batch":
                a["batch"] = 0
            with self.assertRaises(ValueError):
                normalize(c)
        cfg2 = config(HOME / "configs/wall_ocp_think45_sampling4096_20261220.yaml")
        a2 = cfg2["answers"]["gen_yesno"]
        self.assertFalse(a2["greedy"])
        for change in ("temperature", "top_p", "top_k", "stop_strings", "seed"):
            c = deepcopy(cfg2)
            a = c["answers"]["gen_yesno"]
            if change == "temperature":
                a["temperature"] = 0
            if change == "top_p":
                a["top_p"] = 1.5
            if change == "top_k":
                a["top_k"] = -1
            if change == "stop_strings":
                a["stop_strings"] = []
            if change == "seed":
                a["seed"] = -5
            with self.assertRaises(ValueError):
                normalize(c)

    def test_generate_parse_and_report(self):
        from walllab.evaluation.score import report
        from walllab.inference.backend import parse_generated

        spec = dict(tokens=["YES", "NO"], parse=r"ANSWER\s*[:：]\s*\**\s*(YES|NO)\b")
        self.assertEqual(parse_generated(spec, "blah ANSWER: YES"), ("YES", "parsed"))
        self.assertEqual(parse_generated(spec, "ANSWER: no"), ("NO", "parsed"))
        self.assertEqual(parse_generated(spec, "no final"), (None, "unparsed"))
        ans = dict(
            scoring="generate",
            tokens=["YES", "NO"],
            maps_to=[True, False],
            max_new_tokens=8,
            greedy=True,
            parse=r"ANSWER: (YES|NO)",
        )
        cfg = dict(statistics=dict(draws=100, seed=1, contrasts=[]), answers={"g": ans})
        cond = dict(task="contact", model="m", view="v", template="t", answer="g")
        cases = []
        rows = []
        entries = [
            (0, 0, True, "ANSWER: YES"),
            (0, 1, False, "ANSWER: NO"),
            (1, 0, True, "ANSWER: NO"),
            (1, 1, False, "no answer"),
        ]
        for i, (pid, cp, truth, text) in enumerate(entries):
            cases.append(
                dict(
                    id=i,
                    condition=cond,
                    pair_id=pid,
                    copy=cp,
                    order="AB",
                    relation="gt",
                    truth=truth,
                    maps_to=[True, False],
                    epsilon=0,
                    input=dict(tokens=["YES", "NO"]),
                )
            )
            answer = "YES" if text == "ANSWER: YES" else "NO" if text == "ANSWER: NO" else None
            rows.append(
                dict(id=i, text=text, answer=answer, status="parsed" if answer else "unparsed", new_tokens=8)
            )
        out = report(cfg, dict(eligible_pairs=2, planned=4, cases=cases), rows)["results"][0]
        self.assertEqual(out["correct"], 2)
        self.assertAlmostEqual(out["accuracy"]["mean"], 0.5)
        self.assertEqual(out["choices"].get("unparsed"), 1)
        self.assertEqual(out["generation"]["answered"], 3)
        self.assertEqual(out["generation"]["unparsed"], 1)
        self.assertEqual(out["generation"]["capped"], 4)
        self.assertNotIn("repetition", out["generation"])

    def test_min3_probe_plan(self):
        from copy import deepcopy

        from walllab.config.core import normalize
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_min3_probe9_think4096_20261220.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (72, 9))
        self.assertEqual({c["copy"] for c in plan["cases"]}, {1})
        self.assertTrue(all(c["truth"] for c in plan["cases"]))
        for task, views in [
            ("post_direction", {"video_post12_high"}),
            ("approach_direction", {"video_pre12_high"}),
            ("speed_slower", {"video_impact12_high"}),
            ("next_distance", {"video_impact12_high"}),
        ]:
            self.assertEqual(
                {c["condition"]["view"] for c in plan["cases"] if c["condition"]["task"] == task}, views
            )
        bad = deepcopy(cfg)
        bad["views"]["video_post12_high"]["member"] = 2
        with self.assertRaises(ValueError):
            normalize(bad)

    def test_visual_controls_plan(self):
        from copy import deepcopy

        from walllab.config.core import normalize
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_visual_controls_probe9_think4096_20261221.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (126, 9))
        self.assertEqual(cfg["views"]["video_post12_gray"]["hide_slots"], [0, 12])
        self.assertEqual(cfg["tasks"]["screen_direction"]["measure"], "screen_x_delta")
        truths = {}
        for c in plan["cases"]:
            k = (c["condition"]["task"], c["condition"]["view"])
            truths.setdefault(k, set()).add(c["truth"])
        self.assertEqual(truths["post_direction", "video_post12_gray"], {True})
        self.assertEqual(truths["post_direction", "video_pre12_high"], {False})
        self.assertEqual(truths["approach_direction", "video_post12_high"], {False})
        self.assertEqual(truths["screen_direction", "video_post12_high"], {True})
        bad = deepcopy(cfg)
        bad["tasks"]["screen_direction"]["compare"] = "second_vs_first"
        with self.assertRaises(ValueError):
            normalize(bad)

    def test_visible_only_plan(self):
        from copy import deepcopy

        from walllab.config.core import normalize
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_visible_only_probe9_think4096_20261221.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (126, 9))
        self.assertEqual(cfg["tasks"]["screen_past_direction"]["measure"], "screen_x_past_delta")
        self.assertEqual(cfg["tasks"]["screen_step_compare"]["measure"], "screen_step_delta")
        self.assertTrue(all(c["truth"] for c in plan["cases"]))
        texts = " ".join(c["input"]["prompt"] for c in plan["cases"])
        for banned in (
            "after the small object hits",
            "before the small object hits",
            "bounced off",
            "after impact",
            "before impact",
        ):
            self.assertNotIn(banned, texts)
        bad = deepcopy(cfg)
        bad["tasks"]["screen_step_compare"]["mode"] = "forecast"
        with self.assertRaises(ValueError):
            normalize(bad)

    def test_semantic_probe_plan(self):
        from copy import deepcopy

        from walllab.config.core import normalize
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_semantic_probe9_think4096_20261221.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (63, 9))
        self.assertEqual(cfg["tasks"]["screen_span_compare"]["measure"], "screen_span_delta")
        self.assertEqual(
            {tuple(c["input"]["tokens"]) for c in plan["cases"]},
            {("LEFT", "RIGHT"), ("FIRST", "LAST"), ("INCREASE", "DECREASE")},
        )
        self.assertTrue(all(c["truth"] for c in plan["cases"]))
        bad = deepcopy(cfg)
        bad["answers"]["left_true"]["maps_to"] = [True, True]
        with self.assertRaises(ValueError):
            normalize(bad)

    def test_truth_balanced_plan(self):
        from copy import deepcopy

        from walllab.config.core import normalize
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_truth_balanced_probe9_think4096_20261221.yaml")
        plan, images = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (81, 9))
        self.assertEqual(cfg["tasks"]["next_distance_step"]["measure"], "distance_step_delta")
        self.assertTrue(all(c["truth"] for c in plan["cases"]))
        self.assertEqual(cfg["views"]["video_post12_flip"]["flip"], "horizontal")
        self.assertIs(cfg["views"]["video_span24_reverse"]["reverse"], True)
        by = {c["condition"]["view"]: c for c in plan["cases"]}

        def sha(v):
            return by[v]["input"]["media"][0]["sha"]

        self.assertNotEqual(sha("video_post12_high"), sha("video_post12_flip"))
        self.assertNotEqual(sha("video_span24_high"), sha("video_span24_reverse"))
        self.assertEqual(
            by["video_post12_gray"]["input"]["media"][0]["sha"],
            by["video_post12_gray"]["input"]["media"][0]["sha"],
        )
        bad = deepcopy(cfg)
        bad["views"]["video_post12_flip"]["flip"] = "vertical"
        with self.assertRaises(ValueError):
            normalize(bad)

    def test_l5_and_bipolar_plans(self):
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_l5_wall18_think4096_20261221.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (54, 18))
        self.assertEqual(len(plan["excluded"]), 0)
        self.assertTrue(all(c["truth"] for c in plan["cases"]))
        cfg2 = config(HOME / "configs/wall_layer_bipolar_probe9_think4096_20261221.yaml")
        plan2, _ = compile_plan(cfg2, HOME)
        self.assertEqual((plan2["planned"], plan2["eligible_pairs"]), (108, 9))
        g = {}
        for c in plan2["cases"]:
            k = (c["condition"]["task"], c["condition"]["view"], c["relation"])
            g.setdefault(k, set()).add(c["truth"])
        self.assertEqual(g["screen_past_direction", "video_post12_high", "lt"], {True})
        self.assertEqual(g["screen_past_direction", "video_post12_high", "gt"], {False})
        self.assertEqual(g["screen_past_direction", "video_post12_flip", "lt"], {False})
        self.assertEqual(g["screen_past_direction", "video_post12_flip", "gt"], {True})
        self.assertEqual(g["screen_span_compare", "video_span24_high", "gt"], {True})
        self.assertEqual(g["screen_span_compare", "video_span24_reverse", "lt"], {True})
        self.assertEqual(g["screen_span_compare", "video_span24_gray", "lt"], {False})

    def test_static_roi_plan(self):
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_static_roi_probe9_think4096_20261221.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (45, 9))
        self.assertEqual({c["copy"] for c in plan["cases"]}, {1})
        g = {}
        for c in plan["cases"]:
            k = (c["condition"]["view"], c["relation"])
            g.setdefault(k, set()).add(c["truth"])
        self.assertEqual(g["post_firstlast", "gt"], {True})
        self.assertEqual(g["pre_firstlast", "gt"], {False})
        self.assertEqual(g["post_last2", "gt"], {True})
        self.assertEqual(g["pre_last2", "gt"], {False})
        self.assertEqual(g["post_firstlast_gray", "gt"], {True})
        media = plan["cases"][0]["input"]["media"]
        self.assertEqual(len(media), 1)
        self.assertEqual(media[0]["kind"], "image")
        self.assertEqual(media[0]["indices"], [15, 26])

    def test_synthetic_2x2_builder(self):
        import tempfile

        from walllab.data.probes import build_synthetic_pilot

        with tempfile.TemporaryDirectory() as d:
            m = build_synthetic_pilot(Path(d), n_scenes=2)
            self.assertEqual(len(m["scenes"]), 2)
            self.assertEqual(len(m["cases"]), 10)
            self.assertEqual(sum(c["truth"] is True for c in m["cases"]), 4)
            self.assertEqual(sum(c["truth"] is False for c in m["cases"]), 4)
            self.assertEqual(sum(c["truth"] is None for c in m["cases"]), 2)
            for si in range(2):
                cells = {
                    (c["e"], c["l"]): c["truth"]
                    for c in m["cases"]
                    if c["scene_index"] == si and c["condition"] == "2x2"
                }
                self.assertEqual(
                    cells,
                    {
                        ("weak", "near"): True,
                        ("strong", "far"): True,
                        ("weak", "far"): False,
                        ("strong", "near"): False,
                    },
                )
                # same-late early swap must share identical late image bytes; same-early late swap shares early image bytes
                by = {
                    (c["e"], c["l"]): c
                    for c in m["cases"]
                    if c["scene_index"] == si and c["condition"] == "2x2"
                }
                self.assertEqual(by["weak", "near"]["image_b"], by["strong", "near"]["image_b"])
                self.assertEqual(by["weak", "near"]["image_a"], by["weak", "far"]["image_a"])
                self.assertNotEqual(by["weak", "near"]["image_a"], by["strong", "near"]["image_a"])
                self.assertNotEqual(by["weak", "near"]["image_b"], by["weak", "far"]["image_b"])
            self.assertTrue(all((Path(d) / c["image_a"]).exists() for c in m["cases"]))
            from walllab.data.probes import make_bipolar_manifest

            bp = Path(d) / "manifest_bipolar.json"
            bm = make_bipolar_manifest(Path(d) / "manifest.json", bp)
            self.assertEqual(len(bm["cases"]), len(m["cases"]) * 2)
            self.assertEqual(sum(c["polarity"] == "pos" for c in bm["cases"]), len(m["cases"]))
            self.assertEqual(sum(c["polarity"] == "neg" for c in bm["cases"]), len(m["cases"]))
            pos = [c for c in bm["cases"] if c["condition"] == "2x2" and c["polarity"] == "pos"]
            neg = [c for c in bm["cases"] if c["condition"] == "2x2" and c["polarity"] == "neg"]
            self.assertTrue(all(p["truth"] is not n["truth"] for p, n in zip(pos, neg)))
            self.assertTrue(
                all("land on" in c["prompt"] for c in pos) and all("miss" in c["prompt"] for c in neg)
            )

    def test_synthetic_v2_center_markers_and_invocation_helpers(self):
        import tempfile

        from walllab.data.probes import (
            RULE_STYLES,
            _answer_spec,
            _extract_answer,
            _parse_obs,
            build_synthetic_pilot,
            make_rule_bipolar_manifest,
        )

        with tempfile.TemporaryDirectory() as d:
            m = build_synthetic_pilot(Path(d), n_scenes=2)
            self.assertEqual(m["schema"], "wall_static_2x2_pilot_v2")
            self.assertEqual(
                m["design"]["visual_design"]["object_width_px"], m["design"]["visual_design"]["pad_width_px"]
            )
            self.assertTrue(m["design"]["visual_design"]["center_markers"])
            for c in m["cases"]:
                if c["condition"] != "2x2":
                    continue
                self.assertEqual(c["truth"], c["center_gap_px"] == 0)
                self.assertEqual(set(c["truth_obs"]), {"A_obj", "A_wall", "B_pad", "B_wall"})
                if c["truth"]:
                    self.assertEqual(c["object_center_x"], c["pad_center_x"])
                else:
                    self.assertGreaterEqual(c["center_gap_px"], 74)
            for st in RULE_STYLES:
                p = Path(d) / f"rule_{st}.json"
                bm = make_rule_bipolar_manifest(Path(d) / "manifest.json", p, st)
                self.assertEqual(len(bm["cases"]), 20)
                self.assertEqual(bm["prompt_style"], st)
                self.assertTrue(
                    all(c["center_markers"] if "center_markers" in c else True for c in bm["cases"])
                )
                self.assertTrue(
                    all("white dot" in c["prompt"] and "nearest face" in c["prompt"] for c in bm["cases"])
                )
                if st == "answer_only":
                    self.assertTrue(all("exactly one word" in c["prompt"] for c in bm["cases"]))
                if st == "coords":
                    self.assertTrue(all("OBS: A_obj=" in c["prompt"] for c in bm["cases"]))
        spec = _answer_spec()
        self.assertEqual(spec["stop_strings"], [])
        self.assertEqual(_extract_answer("reasoning </think>\nANSWER: YES", spec), ("YES", "parsed"))
        self.assertEqual(_extract_answer("reasoning </think>\n\nNO", spec), ("NO", "parsed"))
        self.assertEqual(
            _extract_answer("NO is not final, wait... </think>\nANSWER: YES", spec), ("YES", "parsed")
        )
        self.assertEqual(_extract_answer("loop YES loop YES", spec), (None, "unparsed"))
        self.assertEqual(
            _parse_obs("OBS: A_obj=100, A_wall=200, B_pad=100, B_wall=200\nANSWER: YES"),
            {"A_obj": 100, "A_wall": 200, "B_pad": 100, "B_wall": 200},
        )
        from walllab.data.probes import _collapse_rows, _generation_stats

        rr = [
            dict(
                id="x__s0",
                case_id="x",
                pair_id="s",
                condition="2x2",
                e="weak",
                l="near",
                truth=True,
                answer="YES",
                status="parsed",
                new_tokens=10,
                sample_idx=0,
            ),
            dict(
                id="x__s1",
                case_id="x",
                pair_id="s",
                condition="2x2",
                e="weak",
                l="near",
                truth=True,
                answer="YES",
                status="parsed",
                new_tokens=12,
                sample_idx=1,
            ),
            dict(
                id="x__s2",
                case_id="x",
                pair_id="s",
                condition="2x2",
                e="weak",
                l="near",
                truth=True,
                answer="NO",
                status="parsed",
                new_tokens=8,
                sample_idx=2,
            ),
        ]
        cc = _collapse_rows(rr, 3)
        self.assertEqual(len(cc), 1)
        self.assertEqual(cc[0]["answer"], "YES")
        self.assertAlmostEqual(cc[0]["sample_agreement"], 2 / 3)
        self.assertEqual(
            _generation_stats(rr, spec | {"samples": 3, "max_new_tokens": 10})["sample_consistent_cases"], 0
        )

    def test_real_gapchoose_configs(self):
        from walllab.evaluation.plan import compile_plan
        from walllab.inference.backend import parse_generated

        cfg = config(HOME / "configs/wall_real_c1_gapchoose_instruct_20261222.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["eligible_pairs"], plan["planned"]), (18, 864))
        for tpl in ("coords_gap", "coords_choose"):
            prompt = cfg["prompts"]["templates"][tpl]
            self.assertIn("GAPS: A_gap=", prompt)
            self.assertEqual(prompt.count("{relation}"), 1)
        self.assertNotIn("GAPS", cfg["prompts"]["templates"]["choose"])
        ab = cfg["answers"]["ab"]
        self.assertEqual((ab["tokens"], ab["maps_to"]), (["A", "B"], [False, True]))
        for text, want in [
            ("ANSWER: A", "A"),
            ("ANSWER: B", "B"),
            ("ANSWER: Image A", "A"),
            ("ANSWER: AB", None),
        ]:
            self.assertEqual(parse_generated(ab, text)[0], want)
        by = {}
        for c in plan["cases"]:
            tpl = c["condition"]["template"]
            self.assertEqual(c["condition"]["answer"], "yesno" if tpl == "coords_gap" else "ab")
            if tpl != "coords_gap":
                correct = "B" if c["truth"] else "A"
                self.assertIs(ab["maps_to"][ab["tokens"].index(correct)], c["truth"])
            by[(c["condition"]["view"], tpl, c["order"], c["relation"])] = c
        self.assertEqual(len(by), 4 * 3 * 2 * 2)
        rule = config(HOME / "configs/wall_real_c1_rule_instruct_20261222.yaml")
        rplan, _ = compile_plan(rule, HOME)
        self.assertEqual((rplan["eligible_pairs"], rplan["planned"]), (18, 288))
        for c in rplan["cases"]:
            prompt = c["input"]["prompt"]
            self.assertIn("Decision: If the small object in Image", prompt)
            self.assertIn("choose B; otherwise choose A.", prompt)
            self.assertNotIn("{relation}", prompt)
        vrule = config(HOME / "configs/wall_real_c1_video_rule_instruct_20261222.yaml")
        self.assertEqual(vrule["dataset"]["expected_pairs"] * len(vrule["views"]) * 2 * 2, 288)
        self.assertEqual(vrule["views"]["vid_roi512_t66"]["window"], "t66_local")
        self.assertEqual(
            vrule["views"]["vid_roi512_t66"]["crop_schedule"], "configs/crops/wall18_c1_t66_roi.json"
        )
        vchoose = config(HOME / "configs/wall_real_c1_video_choose_instruct_20261222.yaml")
        self.assertEqual(vchoose["dataset"]["expected_pairs"] * len(vchoose["views"]) * 2 * 2, 288)
        self.assertNotIn("OBS", vchoose["prompts"]["templates"]["choose_video"])
        self.assertIn("{relation}", vchoose["prompts"]["templates"]["choose_video"])

    def test_observation_scoring_and_cohort_helpers(self):
        from copy import deepcopy

        from walllab.config.core import digest, normalize
        from walllab.data.cohorts import build_c1_crops, subset_pairs
        from walllab.evaluation.plan import compile_plan
        from walllab.evaluation.score import report
        from walllab.inference.backend import parse_observation

        spec = dict(
            scoring="observation",
            tokens=["A", "B"],
            maps_to=[False, True],
            max_new_tokens=16,
            greedy=True,
            parse=r"OBS:\s*A_obj=(\d+)\s*,\s*A_wall=(\d+)\s*,\s*B_obj=(\d+)\s*,\s*B_wall=(\d+)",
        )
        self.assertEqual(
            parse_observation(spec, "OBS: A_obj=100, A_wall=300, B_obj=50, B_wall=300"), ("OBS", "parsed")
        )
        self.assertEqual(parse_observation(spec, "no obs"), (None, "unparsed"))
        one = dict(spec, parse=r"OBS:\s*obj=(\d+),\s*wall=(\d+)")
        self.assertEqual(parse_observation(one, "OBS: obj=100, wall=300"), ("OBS", "parsed"))
        self.assertEqual(parse_observation(one, "OBS: obj=100"), (None, "unparsed"))
        cfg = dict(statistics=dict(draws=100, seed=1, contrasts=[]), answers={"obs": spec})
        cond = dict(task="current", model="m", view="v", template="t", answer="obs")
        entries = [
            ("AB", True, "OBS: A_obj=100, A_wall=300, B_obj=50, B_wall=300"),
            ("BA", False, "OBS: A_obj=300, A_wall=100, B_obj=150, B_wall=100"),
        ]
        cases = []
        rows = []
        for i, (order, truth, text) in enumerate(entries):
            cases.append(
                dict(id=i, condition=cond, pair_id="p", copy=0, order=order, relation="gt", truth=truth)
            )
            rows.append(dict(id=i, text=text, answer="OBS", status="parsed", new_tokens=8))
        out = report(cfg, dict(planned=2, eligible_pairs=1, cases=cases), rows)["results"][0]
        self.assertEqual(out["accuracy"]["mean"], 1.0)
        self.assertEqual(out["both_correct"], 1)
        self.assertEqual(out["choices"], {"A": 1, "B": 1})
        self.assertEqual(out["generation"]["answered"], 2)
        cfg2 = deepcopy(config(HOME / "configs/wall_real_c1_video_choose_instruct_20261222.yaml"))
        cfg2["answers"]["ab"]["scoring"] = "observation"
        with self.assertRaises(ValueError):
            normalize(cfg2)
        cfg2["answers"]["ab"]["parse"] = spec["parse"]
        normalize(cfg2)
        obs_cfg = config(HOME / "configs/wall_c1_obs_decouple_20261222.yaml")
        oplan, _ = compile_plan(obs_cfg, HOME)
        self.assertEqual((oplan["eligible_pairs"], oplan["planned"]), (18, 72))
        hobs = config(HOME / "configs/wall_c1_holdout26_obs_decouple_20261222.yaml")
        hoplan, _ = compile_plan(hobs, HOME)
        self.assertEqual((hoplan["eligible_pairs"], hoplan["planned"]), (26, 52))
        hsingle = config(HOME / "configs/wall_c1_holdout26_single_obs_20261222.yaml")
        hsplan, _ = compile_plan(hsingle, HOME)
        self.assertEqual((hsplan["eligible_pairs"], hsplan["planned"]), (26, 52))
        hsingle_vid = config(HOME / "configs/wall_c1_holdout26_single_vid_obs_20261222.yaml")
        hsvplan, _ = compile_plan(hsingle_vid, HOME)
        self.assertEqual((hsvplan["eligible_pairs"], hsvplan["planned"]), (26, 52))
        self.assertTrue(all(c["input"]["media"][0]["kind"] == "video" for c in hsvplan["cases"]))
        self.assertEqual(obs_cfg["answers"]["obs"]["scoring"], "observation")
        for c in oplan["cases"]:
            self.assertNotIn("ANSWER", c["input"]["prompt"])
            self.assertNotIn("{relation}", c["input"]["prompt"])
        hold_cfg = config(HOME / "configs/wall_c1_holdout26_choose_controls_20261222.yaml")
        self.assertEqual((hold_cfg["dataset"]["expected_pairs"], len(hold_cfg["views"])), (26, 5))
        diag_cfg = config(HOME / "configs/wall_c1_video_diag_20261222.yaml")
        self.assertEqual(len(diag_cfg["views"]), 4)
        self.assertEqual(diag_cfg["views"]["vid_full_f12_t66"]["window"], "t66_local_f12")
        single_cfg = config(HOME / "configs/wall_c1_single_obs_20261222.yaml")
        splan, _ = compile_plan(single_cfg, HOME)
        self.assertEqual((splan["eligible_pairs"], splan["planned"]), (18, 108))
        self.assertEqual(single_cfg["views"]["single_vid_roi512_t66"]["layout"], "video")
        self.assertEqual(single_cfg["views"]["single_vid_roi512_t66"]["source"], "each")
        self.assertTrue(all(c["truth"] is None for c in splan["cases"]))
        with tempfile.TemporaryDirectory() as d:
            out_path = Path(d) / "holdout.json"
            res = subset_pairs(
                HOME / "configs/cohorts/wall45_original.json",
                HOME / "configs/cohorts/wall18.json",
                out_path,
                REPO / "data/physion_plusplus/testdata_v1",
                True,
            )
            self.assertEqual((res["pairs"], len(res["skipped"])), (26, 1))
            self.assertEqual(
                res["sha256"], __import__("walllab.core", fromlist=["file_sha"]).file_sha(out_path)
            )
            hold = read(Path(__file__).resolve().parents[1] / "configs/cohorts/wall_holdout26.json")
            self.assertEqual(read(out_path), hold)
            crops = build_c1_crops(
                REPO / "data/physion_plusplus/testdata_v1", HOME / "configs/cohorts/probe3.json", d, "probe3"
            )
            self.assertEqual([w["crops"] for w in crops["written"]], [3, 3])
            for name in ("t21", "t66"):
                body = read(Path(d) / f"probe3_{name}_roi.json")
                self.assertEqual(
                    (body["format"], body["window"], body["sha256"]), (1, name, digest(body["crops"]))
                )


if __name__ == "__main__":
    unittest.main()


class LayerProbe(unittest.TestCase):
    def test_layer_probe_plan(self):
        from copy import deepcopy

        from walllab.config.core import normalize
        from walllab.evaluation.plan import compile_plan

        cfg = config(HOME / "configs/wall_layer_probe3_think4096_20261220.yaml")
        plan, _ = compile_plan(cfg, HOME)
        self.assertEqual((plan["planned"], plan["eligible_pairs"]), (60, 3))
        self.assertEqual(cfg["tasks"]["curtain"]["measure"], "view_occluded")
        bad = deepcopy(cfg)
        bad["tasks"]["curtain"]["compare"] = "second_vs_first"
        with self.assertRaises(ValueError):
            normalize(bad)
        by = {}
        for c in plan["cases"]:
            k = (c["condition"]["task"], c["condition"]["view"])
            by.setdefault(k, set()).add(c["truth"])
        self.assertEqual(by["curtain", "video_full32"], {False})
        self.assertEqual(by["curtain", "video_curtain32"], {True})
        self.assertEqual(by["reversal", "video_impact12"], {True})
        self.assertEqual(by["reversal", "video_pre12"], {False})
        self.assertEqual(by["ratio", "video_impact12"], {False, True})
        self.assertEqual(by["forecast_short", "dual_impact12"], {False, True})

    def test_mid_v2_cohort_and_config(self):
        from walllab.config.core import read
        from walllab.data.cohorts import build_segmented_cohort

        cfg = config(HOME / "configs/wall_ocp_mid_v2_20261225.yaml")
        self.assertEqual(cfg["dataset"]["expected_pairs"], 45)
        self.assertEqual(set(cfg["views"].keys()), {"M_mid_v2", "B3_v2", "pair_M_mid_v2", "pair_B3_v2"})
        self.assertEqual(cfg["views"]["M_mid_v2"]["hide_slots"], [16, 24])
        self.assertEqual(cfg["views"]["B3_v2"]["hide_slots"], [0, 24])
        self.assertEqual(cfg["tasks"]["contact_pair"]["compare"], "second_vs_first")
        self.assertEqual(cfg["answers"]["gen_ab"]["maps_to"], [False, True])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "mid_v2.json"
            res = build_segmented_cohort(HOME / "configs/cohorts/wall45_original.json", out, early_end=110)
            self.assertEqual((res["pairs"], res["clips"], res["slots"]), (45, 90, [16, 8, 8]))
            self.assertEqual(res["sha256"], cfg["dataset"]["sha256"])
            doc = read(out)
            for p in doc["pairs"]:
                for c in p["clips"]:
                    ix = c["schedules"]["mid_v2"]["indices"]
                    self.assertEqual(len(ix), 32)
                    self.assertEqual(ix[0], 0)
                    self.assertEqual(ix[15], 110)
                    self.assertEqual(ix[-1], c["indices"][-1])
                    self.assertLess(ix[23], c["indices"][22])
                    self.assertEqual(ix[24], c["indices"][22])
