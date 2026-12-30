import unittest
from clinic_reference import scores, structure
from cohort import model, t, GlobalMax, MK_UNet_S


class Reference(unittest.TestCase):
    def test_pool(self):
        x = t.randint(0, 3, (4, 7, 11, 17)).float().requires_grad_()
        a = GlobalMax()(x)
        b = t.nn.AdaptiveMaxPool2d(1)(x)
        self.assertTrue(t.equal(a, b))
        self.assertTrue(
            t.equal(t.autograd.grad(a.sum(), x)[0], t.autograd.grad(b.sum(), x)[0])
        )

    def test_arch(self):
        rgb, split, grb = [model(k, 42) for k in ["rgb", "split", "grb"]]
        MK_UNet_S().load_state_dict(rgb.state_dict(), strict=True)
        self.assertEqual(set(split.state_dict()), set(grb.state_dict()))
        for k, v in rgb.state_dict().items():
            if k != "encoder1.0.pconv1.0.weight":
                self.assertTrue(t.equal(v, split.state_dict()[k]))
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(split), count(grb))
        self.assertEqual(count(rgb) - count(split), 8)

    def test_score(self):
        z = t.full((1, 1, 32, 32), -8.0)
        z[:, :, :16] = -1
        y = (z > -2).float()
        n = t.nn.functional.interpolate(y, (24, 48)).bool()
        result = scores(z, y, n)
        self.assertAlmostEqual(result[0], 46 / 47, places=6)
        self.assertEqual(result[1:], [1, 0, 0, 0])
        self.assertLess(structure(16 * y - 8, y), structure(z, y))
