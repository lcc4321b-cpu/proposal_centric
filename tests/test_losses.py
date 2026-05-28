import unittest

import torch

from pcor.losses import proposal_ranking_loss


class ProposalRankingLossTests(unittest.TestCase):
    def test_zero_without_positive_and_negative_pair(self):
        logits = torch.tensor([0.0, 1.0], dtype=torch.float32)
        meta = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                [0.0, 1.0, 20.0, 20.0, 30.0, 30.0],
            ],
            dtype=torch.float32,
        )
        matched = torch.tensor([True, True])

        loss = proposal_ranking_loss(logits, meta, None, matched)

        self.assertEqual(float(loss.item()), 0.0)

    def test_lower_when_positive_ranks_above_negative(self):
        meta = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                [0.0, 1.0, 20.0, 20.0, 30.0, 30.0],
            ],
            dtype=torch.float32,
        )
        matched = torch.tensor([True, False])

        good = proposal_ranking_loss(
            torch.tensor([3.0, -1.0]),
            meta,
            None,
            matched,
            use_detector_score=False,
        )
        bad = proposal_ranking_loss(
            torch.tensor([-1.0, 3.0]),
            meta,
            None,
            matched,
            use_detector_score=False,
        )

        self.assertLess(float(good.item()), float(bad.item()))

    def test_groups_by_image_and_class(self):
        logits = torch.tensor([-2.0, 2.0, 2.0], dtype=torch.float32)
        meta = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                [0.0, 2.0, 20.0, 20.0, 30.0, 30.0],
                [1.0, 1.0, 20.0, 20.0, 30.0, 30.0],
            ],
            dtype=torch.float32,
        )
        matched = torch.tensor([True, False, False])

        loss = proposal_ranking_loss(logits, meta, None, matched, use_detector_score=False)

        self.assertEqual(float(loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
