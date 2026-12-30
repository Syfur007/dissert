import copy
import unittest
from component_manifest import finalize, frame_key
from far import guard


class Components(unittest.TestCase):
    def setUp(self):
        self.m = {"frames": []}
        for i, role in enumerate(
            ("fit", "validation", "diagnostic", "calibration", "alarm")
        ):
            kind = "polyp" if i < 3 else "healthy"
            self.m["frames"].append(
                dict(
                    patient=f"p{i}",
                    group=f"g{i}",
                    kind=kind,
                    frame="same.jpg",
                    role=role,
                    pixel_hash=f"h{i}",
                    mask_pixels="mask" if i < 3 else None,
                )
            )

    def test_unique_keys_and_same_group_duplicate(self):
        d = copy.deepcopy(self.m["frames"][0])
        d["patient"] = "other"
        self.m["frames"].append(d)
        f = finalize(self.m)
        self.assertEqual(len(f["removed_duplicates"]), 1)
        self.assertNotEqual(frame_key(d), frame_key(self.m["frames"][0]))
        guard(f["frames"])

    def test_conflicting_masks_are_quarantined(self):
        d = copy.deepcopy(self.m["frames"][0])
        d.update(patient="other", mask_pixels="different")
        self.m["frames"].append(d)
        another = copy.deepcopy(self.m["frames"][0])
        another.update(patient="third", group="gthird", pixel_hash="other")
        self.m["frames"].append(another)
        self.assertEqual(len(finalize(self.m)["quarantined_conflicts"]), 2)

    def test_cross_role_and_mixed_positive_rejected(self):
        d = copy.deepcopy(self.m["frames"][0])
        d.update(patient="other", role="validation")
        self.m["frames"].append(d)
        with self.assertRaises(ValueError):
            finalize(self.m)
        d["role"] = "calibration"
        d["kind"] = "healthy"
        with self.assertRaises(ValueError):
            finalize(self.m)


if __name__ == "__main__":
    unittest.main()
