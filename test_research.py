import unittest
import numpy as np


class TestMetrics(unittest.TestCase):
    def test_geometry(self):
        from metrics import vendi, evaluate
        self.assertAlmostEqual(vendi(np.eye(4)), 4)
        self.assertAlmostEqual(vendi(np.ones((4, 2))), 1)
        scores = evaluate(np.array([[1.], [2.], [5.]]), np.array([[1.5], [9.]]), k=1)
        self.assertAlmostEqual(scores["coverage"], 2/3)
        self.assertAlmostEqual(scores["density"], 1)

    def test_mixing(self):
        from augmentation import amplitude_mix
        x = np.random.default_rng(1).random((16, 16))
        y = x[::-1]
        np.testing.assert_array_equal(amplitude_mix(x, y, 0)[0], x)
        np.testing.assert_allclose(amplitude_mix(x, x, .1)[0], x, atol=1e-6)


class TestModels(unittest.TestCase):
    def test_roundtrip(self):
        import torch
        from models import WholeVQ, WholePrior, sample_codes
        torch.set_num_threads(2)
        torch.manual_seed(1)
        v = WholeVQ(channel=16, residual=8, embed_dim=4, n_embed=8).eval()
        for q in (v.quantize_t, v.quantize_b):
            q.initialize(torch.randn(8, 4), torch.ones(8), 8)
        x = torch.rand(1, 1, 32, 32)
        _, _, _, t, b = v.encode(x)
        self.assertEqual(v.decode_code(t, b).shape, x.shape)
        condition = None
        for level, grid in [("top", 2), ("bottom", 4)]:
            p = WholePrior(level, channel=32, residual=32, blocks=1,
                           residuals=1, outputs=1, conditions=1,
                           condition_channel=16, n_embed=8, grid=grid)
            condition = sample_codes(p.eval(), 10, condition, temperature=1.05)
            self.assertEqual(condition.shape, (1, grid, grid))


if __name__ == "__main__":
    unittest.main()
