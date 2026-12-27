import unittest
from pathlib import Path

import numpy as np

import walllab.data.cohort as cohort
import walllab.data.dataset as T
from walllab.config.core import read  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
WALLLAB = Path(__file__).resolve().parents[1]

MANIFEST = REPO / "outputs/training_v1/manifest.json"


def traj(xs):
    return [(float(x), 50.0, 400.0) for x in xs]


class TrainingLabelTests(unittest.TestCase):
    def test_direction_under_crop_flip_reverse(self):
        tr = traj([40 + 2 * i for i in range(12)])  # moves right by 22 px
        self.assertEqual(T.screen_direction_label(tr, min_abs=6.0)[0], "RIGHT")
        crop = [20, 0, 148, 128]
        cropped = T.project_trajectory(tr, crop=crop)
        label, dx = T.screen_direction_label(cropped, min_abs=6.0)
        self.assertEqual(label, "RIGHT")
        self.assertGreater(dx, 20)
        flipped = T.project_trajectory(tr, crop=crop, flip=True)
        label, dx = T.screen_direction_label(flipped, min_abs=6.0)
        self.assertEqual(label, "LEFT")
        self.assertAlmostEqual(dx, -(cropped[-1][0] - cropped[0][0]), places=6)
        rev = T.project_trajectory(tr, crop=crop, reverse=True)
        self.assertEqual(T.screen_direction_label(rev, min_abs=6.0)[0], "LEFT")
        both = T.project_trajectory(tr, crop=crop, flip=True, reverse=True)
        self.assertEqual(T.screen_direction_label(both, min_abs=6.0)[0], "RIGHT")

    def test_span_under_mirror_reverse(self):
        xs = [50, 54, 58, 62, 66, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88]
        tr = traj(xs)  # first quarter +20, last quarter +5 -> FIRST
        label, parts = T.span_label(tr, min_abs=1.0)
        self.assertEqual(label, "FIRST")
        self.assertAlmostEqual(parts["first"], 20.0)
        self.assertAlmostEqual(parts["last"], 5.0)
        crop = [20, 0, 148, 128]
        self.assertEqual(T.span_label(T.project_trajectory(tr, crop=crop, flip=True), 1.0)[0], "FIRST")
        self.assertEqual(T.span_label(T.project_trajectory(tr, crop=crop, reverse=True), 1.0)[0], "LAST")
        self.assertEqual(
            T.span_label(T.project_trajectory(tr, crop=crop, flip=True, reverse=True), 1.0)[0], "LAST"
        )

    def test_reversal_under_mirror_reverse(self):
        tr = traj([100, 98, 96, 94, 92, 90, 92, 94, 96, 98, 100, 102])
        self.assertEqual(T.reversal_label(tr, min_abs=4.0)[0], "YES")
        self.assertEqual(T.reversal_label(T.project_trajectory(tr, flip=True), 4.0)[0], "YES")
        self.assertEqual(T.reversal_label(T.project_trajectory(tr, reverse=True), 4.0)[0], "YES")
        no = traj([100, 96, 92, 88, 84, 80, 76, 72, 68, 64, 60, 56])
        self.assertEqual(T.reversal_label(no, min_abs=4.0)[0], "NO")

    def test_c1_mapping_balance_and_trace(self):
        d1, d2 = 1.2, 2.0
        self.assertEqual(T.c1_answer("farther from", d1, d2)[0], "YES")
        self.assertEqual(T.c1_answer("closer to", d1, d2)[0], "NO")
        self.assertEqual(T.c1_answer("farther from", d2, d1)[0], "NO")
        self.assertEqual(T.c1_answer("closer to", d2, d1)[0], "YES")
        for rel, a, b in (
            ("farther from", d1, d2),
            ("closer to", d1, d2),
            ("farther from", d2, d1),
            ("closer to", d2, d1),
        ):
            trace = T.c1_trace(rel, a, b)
            lines = trace.splitlines()
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith("OBS_A: ") and lines[1].startswith("OBS_B: "))
            answer = T.c1_answer(rel, a, b)[0]
            if b > a:
                self.assertIn("closer to", lines[0])
                self.assertIn("farther from", lines[1])
            else:
                self.assertIn("farther from", lines[0])
                self.assertIn("closer to", lines[1])
            yes_semantic = T.c1_answer(rel, a, b)[1]
            self.assertEqual(answer == "YES", yes_semantic)

    def test_ocp_neutral_pad_wording(self):
        self.assertNotIn("yellow", T.PROMPTS["ocp"].lower())
        self.assertIn("target pad", T.PROMPTS["ocp"])
        ty, tn = T.ocp_trace("YES"), T.ocp_trace("NO")
        for t in (ty, tn):
            self.assertNotIn("yellow", t.lower())
            self.assertIn("target pad", t)
        self.assertIn("does not carry", tn)
        self.assertIn("carries it", ty)
        self.assertNotIn("does not", ty)

    def test_wall_side_flip(self):
        self.assertEqual(T.wall_side_label(180.0), "RIGHT")
        self.assertEqual(T.wall_side_label(T.W - 1 - 180.0), "LEFT")

    def test_ocp_schedule(self):
        idx = T.ocp_schedule(300)
        self.assertEqual(len(idx), 32)
        self.assertEqual(idx[0], 0)
        self.assertEqual(idx[-1], 300)
        self.assertEqual(idx, sorted(set(idx)))
        self.assertTrue(all(0 <= x <= 300 for x in idx))

    def test_wall_side_balance_helper(self):
        cands = []
        for li, label in enumerate(("LEFT", "RIGHT")):
            for fi, flip in enumerate((False, True)):
                for i in range(10):
                    cands.append(
                        dict(answer=label, flip=flip, i=i, trial={"trial_id": f"{label}_{flip}_{i}"})
                    )
        chosen = T.take_balanced_by_flag(cands, 20, seed="x")
        self.assertEqual(sum(c["answer"] == "LEFT" for c in chosen), 10)
        self.assertEqual(sum(c["flip"] for c in chosen), 10)

    def test_global_usage_cap_is_respected(self):
        import collections

        old_usage, old_cap = T._ACTIVE_USAGE, T._USAGE_CAP
        try:
            T._USAGE_CAP = 5
            T._ACTIVE_USAGE = collections.Counter({"hot": 4})
            cands = []
            for tid in ("hot", "cold"):
                for label in ("YES", "NO"):
                    cands.append(dict(answer=label, trial={"trial_id": tid}, flip=False))
                    cands.append(dict(answer=label, trial={"trial_id": tid}, flip=True))
            chosen = T.take_balanced_by_flag(cands, 4, seed="cap")
            self.assertEqual(len(chosen), 4)
            self.assertLessEqual(sum(c["trial"]["trial_id"] == "hot" for c in chosen), 1)
            self.assertLessEqual(T._ACTIVE_USAGE["hot"], 5)
            self.assertEqual(T._ACTIVE_USAGE["hot"] + T._ACTIVE_USAGE["cold"] - 4, 4)
            self.assertLessEqual(max(T._ACTIVE_USAGE.values()), 5)
        finally:
            T._ACTIVE_USAGE, T._USAGE_CAP = old_usage, old_cap

    def test_measure_parity_with_walllab(self):
        if not MANIFEST.exists():
            self.skipTest("training manifest not built")
        manifest = read(MANIFEST)
        entry = next(
            e
            for e in manifest["trials"]
            if e["pool"] == "train"
            and e["eligible"]
            and e["dir"] == "bouncy_wall-zld=0-target=bowl"
            and e["stem"] == "0000"
        )
        root = Path(manifest["subset_root"])
        tr = T.Trial(root, entry)
        t = entry["impact"]
        clip = {"video": entry["video_rel"].removeprefix("train/"), "impact": t}
        src = cohort.native(root / "train", clip)
        k = t + 11
        m_past = cohort.measure(src, {"measure": "screen_x_past_delta"}, k)
        ours_past = tr.centroid(k)[0] - tr.centroid(k - 3)[0]
        self.assertAlmostEqual(m_past, ours_past, places=6)
        m_span = cohort.measure(src, {"measure": "screen_span_delta"}, k)
        inds = list(range(t - 12, t + 12))
        label, parts = T.span_label(tr.traj(inds))
        self.assertAlmostEqual(m_span, parts["diff"], places=6)
        self.assertEqual(label, "FIRST" if m_span > 0 else "LAST")
        m_step = cohort.measure(src, {"measure": "distance_step_delta"}, k)
        ours_step = tr.normal_distance(k + 1) - tr.normal_distance(k)
        self.assertAlmostEqual(m_step, ours_step, places=6)
        # Rendering transform parity: crop -> flip -> reverse.
        window = {
            "anchor": "first_wall_collision",
            "offsets": [-12, -1],
            "stride": 1,
            "fps": 30,
            "time": "local",
        }
        base_view = dict(layout="video", crop=None, size=[T.W, T.H])
        orig, _ = cohort.render(src, window, base_view, "bicubic")
        flipped, _ = cohort.render(src, window, dict(base_view, flip="horizontal"), "bicubic")
        np.testing.assert_array_equal(flipped, orig[:, :, ::-1])
        reversed_, _ = cohort.render(src, window, dict(base_view, reverse=True), "bicubic")
        np.testing.assert_array_equal(reversed_, orig[::-1])
        both, _ = cohort.render(src, window, dict(base_view, flip="horizontal", reverse=True), "bicubic")
        np.testing.assert_array_equal(both, orig[::-1, :, ::-1])
        # Projected trajectory must match rendered pixel geometry sign.
        traj = tr.traj(inds)
        crop = [32, 0, 160, 128]
        out = T.project_trajectory(traj, crop=crop, flip=True, reverse=True)
        out_base = T.project_trajectory(traj, crop=crop)
        base_label = T.screen_direction_label(out_base)[0]
        self.assertNotEqual(
            T.screen_direction_label(T.project_trajectory(traj, crop=crop, flip=True))[0], base_label
        )
        self.assertNotEqual(
            T.screen_direction_label(T.project_trajectory(traj, crop=crop, reverse=True))[0], base_label
        )
        self.assertEqual(T.screen_direction_label(out)[0], base_label)


if __name__ == "__main__":
    unittest.main()
