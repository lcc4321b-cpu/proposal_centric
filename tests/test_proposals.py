import unittest

import torch

from pcor.proposals import (
    ProposalSet,
    append_proposals,
    apply_box_deltas,
    assign_proposals_to_gt,
    encode_box_deltas,
    limit_proposals_per_image,
    memory_rescue_proposals,
    proposal_nms_indices,
)


class ProposalUtilsTests(unittest.TestCase):
    def test_box_deltas_round_trip(self):
        proposals = torch.tensor([[10.0, 10.0, 30.0, 30.0]], dtype=torch.float32)
        gt = torch.tensor([[12.0, 8.0, 34.0, 28.0]], dtype=torch.float32)
        deltas = encode_box_deltas(proposals, gt)
        restored = apply_box_deltas(proposals, deltas)
        self.assertTrue(torch.allclose(restored, gt, atol=1e-4))

    def test_assign_proposals_to_gt_preserves_visibility_and_ids(self):
        proposals = ProposalSet(
            boxes=torch.tensor([[0.0, 1.0, 10.0, 10.0, 30.0, 30.0]], dtype=torch.float32),
            scores=torch.tensor([0.9], dtype=torch.float32),
        )
        gt = torch.tensor([[0.0, 1.0, 11.0, 11.0, 31.0, 31.0]], dtype=torch.float32)
        gt_ids = torch.tensor([42], dtype=torch.long)
        gt_vis = torch.tensor([3], dtype=torch.long)

        assigned, counts = assign_proposals_to_gt(proposals, gt, gt_ids, gt_vis, batch_size=1, iou_thres=0.5)

        self.assertEqual(int(assigned["gt_index"][0].item()), 0)
        self.assertEqual(int(assigned["ids"][0].item()), 42)
        self.assertEqual(int(assigned["vis"][0].item()), 3)
        self.assertEqual(counts["matched_gt"], 1)
        self.assertEqual(counts["matched_proposal"], 1)

    def test_limit_proposals_per_image_keeps_top_scores_per_frame(self):
        proposals = ProposalSet(
            boxes=torch.tensor(
                [
                    [0.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                    [0.0, 1.0, 1.0, 1.0, 11.0, 11.0],
                    [0.0, 1.0, 2.0, 2.0, 12.0, 12.0],
                    [1.0, 2.0, 3.0, 3.0, 13.0, 13.0],
                    [1.0, 2.0, 4.0, 4.0, 14.0, 14.0],
                ],
                dtype=torch.float32,
            ),
            scores=torch.tensor([0.1, 0.9, 0.5, 0.3, 0.8], dtype=torch.float32),
        )

        limited = limit_proposals_per_image(proposals, max_per_image=2)

        self.assertEqual(len(limited), 4)
        self.assertCountEqual([round(float(v), 4) for v in limited.scores.tolist()], [0.9, 0.5, 0.8, 0.3])
        self.assertTrue(torch.equal(limited.boxes[:, 0].long(), torch.tensor([0, 0, 1, 1], dtype=torch.long)))

    def test_proposal_nms_indices_runs_per_image_and_class(self):
        proposals = ProposalSet(
            boxes=torch.tensor(
                [
                    [0.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                    [0.0, 1.0, 1.0, 1.0, 11.0, 11.0],
                    [0.0, 2.0, 1.0, 1.0, 11.0, 11.0],
                    [1.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                ],
                dtype=torch.float32,
            ),
            scores=torch.tensor([0.9, 0.7, 0.6, 0.8], dtype=torch.float32),
        )

        keep = proposal_nms_indices(proposals, iou_threshold=0.5)

        self.assertEqual(keep.tolist(), [0, 2, 3])

    def test_append_proposals_preserves_order(self):
        base = ProposalSet(
            boxes=torch.tensor([[0.0, 1.0, 0.0, 0.0, 10.0, 10.0]], dtype=torch.float32),
            scores=torch.tensor([0.9], dtype=torch.float32),
        )
        extra = ProposalSet(
            boxes=torch.tensor([[0.0, 2.0, 20.0, 20.0, 30.0, 30.0]], dtype=torch.float32),
            scores=torch.tensor([0.4], dtype=torch.float32),
        )

        merged = append_proposals(base, extra)

        self.assertEqual(len(merged), 2)
        self.assertTrue(torch.allclose(merged.scores, torch.tensor([0.9, 0.4], dtype=torch.float32)))

    def test_memory_rescue_proposals_skips_current_overlaps_and_limits_count(self):
        current = ProposalSet(
            boxes=torch.tensor([[0.0, 1.0, 0.0, 0.0, 10.0, 10.0]], dtype=torch.float32),
            scores=torch.tensor([0.9], dtype=torch.float32),
        )
        memory_slots = [
            {
                "memory_boxes": torch.tensor(
                    [
                        [0.0, 1.0, 1.0, 1.0, 11.0, 11.0],
                        [0.0, 2.0, 30.0, 30.0, 42.0, 42.0],
                        [0.0, 3.0, 50.0, 50.0, 60.0, 60.0],
                    ],
                    dtype=torch.float32,
                ),
                "scores": torch.tensor([0.9, 0.7, 0.6], dtype=torch.float32),
                "survival_scores": torch.tensor([0.9, 0.8, 0.2], dtype=torch.float32),
            }
        ]

        rescue = memory_rescue_proposals(
            current,
            memory_slots,
            max_per_image=1,
            suppress_iou=0.3,
            min_score=0.1,
            score_decay=1.0,
            nms_iou=0.5,
        )

        self.assertEqual(len(rescue), 1)
        self.assertEqual(int(rescue.boxes[0, 1].item()), 2)


if __name__ == "__main__":
    unittest.main()
