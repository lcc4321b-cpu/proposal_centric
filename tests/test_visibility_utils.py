import unittest

import torch

from pcor.visibility_utils import visibility_weight_lookup, weighted_loss_mean


class VisibilityUtilsTests(unittest.TestCase):
    def test_visibility_weight_lookup_uses_token_specific_weights(self):
        tokens = torch.tensor([1, 2, 4], dtype=torch.long)
        weights = visibility_weight_lookup(tokens, [1.0, 3.0, 2.0], default=0.5)

        expected = torch.tensor([3.0, 2.0, 0.5], dtype=torch.float32)
        self.assertTrue(torch.allclose(weights, expected, atol=1e-6))

    def test_visibility_weight_lookup_handles_empty_tokens(self):
        tokens = torch.zeros((0,), dtype=torch.long)
        weights = visibility_weight_lookup(tokens, [1.0, 2.0], default=0.5)

        self.assertEqual(tuple(weights.shape), (0,))
        self.assertEqual(weights.dtype, torch.float32)

    def test_weighted_loss_mean_matches_manual_result(self):
        losses = torch.tensor([2.0, 6.0, 10.0], dtype=torch.float32)
        weights = torch.tensor([3.0, 1.0, 2.0], dtype=torch.float32)

        actual = weighted_loss_mean(losses, weights)
        expected = (losses * weights).sum() / weights.sum()
        self.assertAlmostEqual(float(actual.item()), float(expected.item()), places=6)


if __name__ == "__main__":
    unittest.main()
