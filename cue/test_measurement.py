import unittest as u
import numpy as np
import measurement as m
from study import matrix, operating_point
import json


class Tests(u.TestCase):
    def test_gt(self):
        self.assertEqual(
            m.truth(np.array([[0, 1, 127, 128, 255]], np.uint8)).tolist(),
            [[False, False, False, True, True]],
        )

    def test_native(self):
        p = np.array([[0.4, 0.8]])
        np.testing.assert_allclose(m.native(p, (1, 3)), [[0.4, 0.6, 0.8]], atol=1e-6)
        self.assertEqual(m.predict(p, (1, 3)).tolist(), [[False, True, True]])

    def test_ties(self):
        self.assertFalse(m.predict([[0, 1]], (1, 3))[0, 1])

    def test_bins(self):
        self.assertEqual(
            [m.area_bin(np.arange(1000)[None] < k) for k in (9, 10, 49, 50, 199, 200)],
            [0, 1, 1, 2, 2, 3],
        )

    def test_support(self):
        rows = [
            dict(
                id=str(i),
                positive=(2 + (i < 58)) if i < 187 else 0,
                normal=(15 + (i < 142)) if i < 187 else 17 + (i < 433),
            )
            for i in range(455)
        ]
        ann = [
            (r["id"], str(i), np.full((2, 3), 128, np.uint8), (2, 3))
            for r in rows
            for i in range(r["positive"])
        ]
        s = m.support(rows, ann)
        self.assertEqual(
            [s[r][3]["patients"] for r in ["fit", "validation", "diagnostic"]],
            [122, 25, 40],
        )
        self.assertTrue(s["diagnostic"][0]["descriptive_only"])
        for bad in [ann[:-1], ann + [ann[0]]]:
            with self.assertRaises(ValueError):
                m.support(rows, bad)

    def test_alarm(self):
        hit = (1, 10, 1)
        zero = (0, 10, 0)
        rows = {"a": {"a1": hit}, "b": {i: hit if i == 0 else zero for i in range(10)}}
        out = m.negatives(rows, rows)
        self.assertAlmostEqual(out["full"]["patient_equal_frame_alarm"], 0.55)
        self.assertEqual(out["full"]["any_frame_patient_alarm"], 1)
        self.assertAlmostEqual(out["full"]["achieved_pixel_fpr"], 0.055)
        self.assertEqual(out["equal"]["frames"], 2)
        self.assertEqual(out["strata"]["10"]["patients"], 1)
        self.assertEqual(
            m.negatives(rows, rows, 100)["full"]["any_frame_patient_alarm"], 0
        )
        with self.assertRaises(ValueError):
            m.negatives({"a": rows["a"]}, rows)

    def test_component(self):
        self.assertEqual(m.frame_stats(np.eye(12, dtype=bool)), (12, 144, 1))
        self.assertEqual(m.frame_stats(np.ones((10, 10), bool)), (100, 100, 100))

    def test_grid(self):
        self.assertEqual(m.probability_histogram([[0.3]])[3000], 1)
        h = np.zeros((68, 10001))
        h[:, 3000] = 999
        h[:, 8000] = 1
        t, f = operating_point(h)
        self.assertEqual(t, 0.3)
        self.assertAlmostEqual(f, 0.001)

    def test_runs(self):
        with open("runs.json") as f:
            self.assertEqual(matrix(), json.load(f))


if __name__ == "__main__":
    u.main()
