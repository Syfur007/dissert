import unittest, zipfile, io
import numpy as np
from PIL import Image
from inventory import inspect, index


class TestInventory(unittest.TestCase):
    def test_bad(self):
        for name in ["../bad", "Patient1/Polyp/1.jpeg", "Patient4/BinaryMask/5.jpg"]:
            with zipfile.ZipFile(io.BytesIO(), "w") as z:
                z.writestr(name, b"x")
                with self.assertRaises(ValueError):
                    index(z)

    def test_fixture(self):
        rng = np.random.default_rng(20261228)

        def png(x):
            b = io.BytesIO()
            Image.fromarray(x).save(b, "PNG")
            return b.getvalue()

        mask = png(np.array([[127, 128] * 8] * 16, np.uint8))
        with zipfile.ZipFile(io.BytesIO(), "w") as z:
            for i in range(455):
                pos = 2 + (i < 58) if i < 187 else 0
                normal = 15 + (i < 142) if i < 187 else 17 + (i < 433)
                for kind, n in [("Healthy", normal), ("Polyp", pos)]:
                    for j in range(n):
                        path = f"Patient{i}/{kind}/{j}.png"
                        z.writestr(
                            path,
                            png(rng.integers(256, size=(16, 16, 3), dtype=np.uint8)),
                        )
                        if kind == "Polyp":
                            z.writestr(path.replace("Polyp", "BinaryMask"), mask)
            d = inspect(z)
            self.assertEqual(len(d["frames"]), 8181)
            self.assertEqual(sum(r["role"] == "excluded" for r in d["frames"]), 2947)
            self.assertEqual(d["area"]["diagnostic"][3]["patients"], 40)
            self.assertEqual(d["status"], "REVIEW_REQUIRED")


if __name__ == "__main__":
    unittest.main()
