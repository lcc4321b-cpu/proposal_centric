import unittest

import torch
import torch.nn as nn

from pcor.multimodal_head import ProposalMultimodalHead, visibility_tokens_to_prior


class MultimodalHeadTests(unittest.TestCase):
    def test_multimodal_forward_shapes(self):
        cfg = {
            "imgsz": 64,
            "num_classes": 10,
            "roi_align": {"out_size": 3},
            "proposal_head": {"embed_dim": 32, "fusion_dim": 32, "visibility_bins": 5},
            "temporal_memory": {"enabled": True, "length": 2},
            "id_classification": {"num_ids": 0},
        }
        head = ProposalMultimodalHead(cfg)
        feat = torch.randn(1, 24, 16, 16)
        proposals = torch.tensor(
            [
                [0.0, 1.0, 8.0, 8.0, 24.0, 24.0],
                [0.0, 2.0, 16.0, 16.0, 32.0, 32.0],
            ],
            dtype=torch.float32,
        )
        lidar = torch.randn(2, 10)
        history = torch.randn(2, 1, 32)
        history_mask = torch.tensor([[True], [False]])

        out = head.multimodal_forward(
            feat,
            proposals,
            proposal_scores=torch.tensor([0.8, 0.6]),
            lidar_stats=lidar,
            history=history,
            history_mask=history_mask,
        )

        self.assertEqual(tuple(out["meta"].shape), (2, 6))
        self.assertEqual(tuple(out["visibility_logits"].shape), (2, 5))
        self.assertEqual(tuple(out["score_logits"].shape), (2,))
        self.assertEqual(tuple(out["survival_logits"].shape), (2,))
        self.assertEqual(tuple(out["box_deltas"].shape), (2, 4))
        self.assertEqual(tuple(out["next_box_deltas"].shape), (2, 4))
        self.assertEqual(tuple(out["visibility_prior"].shape), (2, 3))

    def test_visibility_prior_directly_modulates_gate_when_enabled(self):
        cfg = {
            "imgsz": 64,
            "num_classes": 10,
            "roi_align": {"out_size": 3},
            "proposal_head": {
                "embed_dim": 2,
                "fusion_dim": 2,
                "visibility_bins": 5,
                "visibility_gate_alpha": 1.0,
            },
        }
        head = ProposalMultimodalHead(cfg)

        def fake_roi_features(feat, boxes, out_size):
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32), boxes[:, :6]

        def fake_geo_features(meta, proposal_scores=None):
            return torch.tensor([[0.25, 0.75], [0.75, 0.25]], dtype=torch.float32)

        class FixedVisibility(nn.Module):
            def forward(self, x):
                return torch.tensor(
                    [
                        [0.0, 0.0, 0.0, 0.0, 12.0],
                        [0.0, 12.0, 0.0, 0.0, 0.0],
                    ],
                    dtype=x.dtype,
                    device=x.device,
                )

        class ZeroGate(nn.Module):
            def forward(self, x):
                return torch.zeros((x.shape[0], 3), dtype=x.dtype, device=x.device)

        head.roi_features = fake_roi_features
        head.proposal_geo_features = fake_geo_features
        head.geo_encoder = nn.Identity()
        head.lidar_encoder = nn.Identity()
        head.visibility_head = FixedVisibility()
        head.fusion_gate = ZeroGate()

        feat = torch.randn(1, 4, 16, 16)
        proposals = torch.tensor(
            [
                [0.0, 1.0, 8.0, 8.0, 24.0, 24.0],
                [0.0, 2.0, 16.0, 16.0, 32.0, 32.0],
            ],
            dtype=torch.float32,
        )
        lidar = torch.tensor([[0.1, 0.9], [0.9, 0.1]], dtype=torch.float32)

        out = head.multimodal_forward(
            feat,
            proposals,
            proposal_scores=torch.tensor([0.8, 0.6]),
            lidar_stats=lidar,
            use_lidar=True,
            disable_gate=False,
        )

        gate = out["fusion_gate"]
        prior = out["visibility_prior"]
        self.assertTrue(torch.allclose(gate, prior, atol=1e-6))
        self.assertGreater(float(gate[0, 0].item()), float(gate[1, 0].item()))
        self.assertGreater(float(gate[1, 1].item()), float(gate[0, 1].item()))

    def test_disable_gate_keeps_uniform_weights_even_with_visibility_prior(self):
        cfg = {
            "imgsz": 64,
            "num_classes": 10,
            "roi_align": {"out_size": 3},
            "proposal_head": {
                "embed_dim": 2,
                "fusion_dim": 2,
                "visibility_bins": 5,
                "visibility_gate_alpha": 1.0,
            },
        }
        head = ProposalMultimodalHead(cfg)

        def fake_roi_features(feat, boxes, out_size):
            return torch.tensor([[1.0, 0.0]], dtype=torch.float32), boxes[:, :6]

        def fake_geo_features(meta, proposal_scores=None):
            return torch.tensor([[0.25, 0.75]], dtype=torch.float32)

        class FixedVisibility(nn.Module):
            def forward(self, x):
                return torch.tensor([[0.0, 12.0, 0.0, 0.0, 0.0]], dtype=x.dtype, device=x.device)

        class ZeroGate(nn.Module):
            def forward(self, x):
                return torch.zeros((x.shape[0], 3), dtype=x.dtype, device=x.device)

        head.roi_features = fake_roi_features
        head.proposal_geo_features = fake_geo_features
        head.geo_encoder = nn.Identity()
        head.lidar_encoder = nn.Identity()
        head.visibility_head = FixedVisibility()
        head.fusion_gate = ZeroGate()

        feat = torch.randn(1, 4, 16, 16)
        proposals = torch.tensor([[0.0, 1.0, 8.0, 8.0, 24.0, 24.0]], dtype=torch.float32)
        lidar = torch.tensor([[0.1, 0.9]], dtype=torch.float32)

        out = head.multimodal_forward(
            feat,
            proposals,
            proposal_scores=torch.tensor([0.8]),
            lidar_stats=lidar,
            use_lidar=True,
            disable_gate=True,
        )

        expected = torch.full((1, 3), 1.0 / 3.0, dtype=torch.float32)
        self.assertTrue(torch.allclose(out["fusion_gate"], expected, atol=1e-6))

    def test_visibility_tokens_to_prior_tracks_visibility_strength(self):
        tokens = torch.tensor([1, 4], dtype=torch.long)
        prior = visibility_tokens_to_prior(tokens, use_lidar=True, num_bins=5, dtype=torch.float32)

        self.assertEqual(tuple(prior.shape), (2, 3))
        self.assertTrue(torch.allclose(prior.sum(dim=1), torch.ones(2), atol=1e-6))
        self.assertGreater(float(prior[1, 0].item()), float(prior[0, 0].item()))
        self.assertGreater(float(prior[0, 1].item()), float(prior[1, 1].item()))


if __name__ == "__main__":
    unittest.main()
