import subprocess
import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


class EvalCliTests(unittest.TestCase):
    def test_help_runs_without_runtime_ultralytics_import(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "eval_proposals.py"), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--proposal_source", proc.stdout)
        self.assertIn("--frames_json", proc.stdout)

    def test_load_joint_ckpt_allows_head_none(self):
        from scripts.eval_proposals import load_joint_ckpt

        model = torch.nn.Linear(2, 2)
        ckpt = ROOT / "tests" / "_tmp_eval_ckpt.pt"
        try:
            torch.save({"yolo": model.state_dict()}, ckpt)
            load_joint_ckpt(None, model, str(ckpt))
        finally:
            if ckpt.exists():
                ckpt.unlink()

    def test_predict_proposals_detector_uses_separate_detector_and_feature_model(self):
        from scripts.eval_proposals import predict_proposals

        class FakeBoxes:
            def __init__(self):
                self.xyxy = torch.tensor(
                    [
                        [10.0, 20.0, 30.0, 40.0],
                        [11.0, 21.0, 31.0, 41.0],
                    ],
                    dtype=torch.float32,
                )
                self.cls = torch.tensor([1.0, 1.0], dtype=torch.float32)
                self.conf = torch.tensor([0.9, 0.2], dtype=torch.float32)

        class FakeResult:
            def __init__(self):
                self.boxes = FakeBoxes()

        class FakeDetector:
            def __init__(self):
                self.calls = 0

            def predict(self, **kwargs):
                self.calls += 1
                return [FakeResult()]

        class FakeHook:
            def __init__(self):
                self.feat = None

        class FakeFeatureModel:
            def __init__(self, hook):
                self.calls = 0
                self.hook = hook

            def __call__(self, img):
                self.calls += 1
                self.hook.feat = torch.ones((img.shape[0], 8, 4, 4), dtype=torch.float32, device=img.device)
                return torch.empty(0, device=img.device)

        detector = FakeDetector()
        hook = FakeHook()
        feature_model = FakeFeatureModel(hook)
        img = torch.zeros((1, 3, 16, 16), dtype=torch.float32)
        gt = torch.zeros((0, 6), dtype=torch.float32)

        proposals, feat = predict_proposals(
            detector_yolo=detector,
            feature_model=feature_model,
            hook=hook,
            img=img,
            gt=gt,
            proposal_source="detector",
            device_str="cpu",
            det_conf=0.25,
            det_iou=0.7,
            device=torch.device("cpu"),
            max_props_per_image=1,
        )

        self.assertEqual(detector.calls, 1)
        self.assertEqual(feature_model.calls, 1)
        self.assertEqual(len(proposals), 1)
        self.assertAlmostEqual(float(proposals.scores[0].item()), 0.9, places=6)
        self.assertEqual(tuple(feat.shape), (1, 8, 4, 4))

    def test_load_joint_ckpt_materializes_lazy_proj_layer(self):
        from scripts.eval_proposals import load_joint_ckpt
        from pcor.multimodal_head import ProposalMultimodalHead

        head = ProposalMultimodalHead({"imgsz": 640, "proposal_head": {"embed_dim": 8, "fusion_dim": 8}})
        self.assertIsNone(head.proj)

        ckpt = ROOT / "tests" / "_tmp_head_ckpt.pt"
        try:
            torch.save(
                {
                    "proposal_head": {
                        "proj.weight": torch.full((8, 4), 0.5),
                        "proj.bias": torch.full((8,), 0.25),
                    }
                },
                ckpt,
            )
            load_joint_ckpt(head, None, str(ckpt))
            self.assertIsNotNone(head.proj)
            self.assertEqual(tuple(head.proj.weight.shape), (8, 4))
            self.assertAlmostEqual(float(head.proj.weight.mean().item()), 0.5, places=6)
            self.assertAlmostEqual(float(head.proj.bias.mean().item()), 0.25, places=6)
        finally:
            if ckpt.exists():
                ckpt.unlink()

    def test_should_load_feature_yolo_from_ckpt_skips_detector_when_yolo_frozen(self):
        from scripts.eval_proposals import should_load_feature_yolo_from_ckpt

        self.assertFalse(should_load_feature_yolo_from_ckpt({"freeze_yolo": True}, "detector"))
        self.assertTrue(should_load_feature_yolo_from_ckpt({"freeze_yolo": False}, "detector"))
        self.assertTrue(should_load_feature_yolo_from_ckpt({"freeze_yolo": True}, "gt"))

    def test_build_inference_history_masks_class_mismatch_without_index_error(self):
        from collections import deque
        from scripts.eval_proposals import build_inference_history

        current_boxes = torch.tensor(
            [
                [0.0, 0.0, 10.0, 10.0],
                [10.0, 10.0, 20.0, 20.0],
            ],
            dtype=torch.float32,
        )
        current_cls = torch.tensor([0, 1], dtype=torch.long)
        memory_slots = deque(
            [
                {
                    "boxes": torch.tensor(
                        [
                            [0.0, 0.0, 0.0, 0.0, 10.0, 10.0],
                            [0.0, 1.0, 10.0, 10.0, 20.0, 20.0],
                        ],
                        dtype=torch.float32,
                    ),
                    "features": torch.tensor(
                        [
                            [1.0, 2.0],
                            [3.0, 4.0],
                        ],
                        dtype=torch.float32,
                    ),
                }
            ]
        )

        history, mask = build_inference_history(current_boxes, current_cls, memory_slots, history_len=1)

        self.assertEqual(tuple(history.shape), (2, 1, 2))
        self.assertTrue(bool(mask[0, 0].item()))
        self.assertTrue(bool(mask[1, 0].item()))

    def test_tensor_boxes_to_records_exports_original_image_space_for_frames_json(self):
        from scripts.eval_proposals import tensor_boxes_to_records

        boxes = torch.tensor(
            [
                [0.0, 1.0, 80.0, 180.0, 240.0, 340.0],
            ],
            dtype=torch.float32,
        )
        frame_meta = {
            "letterbox_scale": 0.4,
            "letterbox_pad": [0.0, 140.0],
            "orig_size": [1600, 900],
        }

        rows = tensor_boxes_to_records(boxes, scores=torch.tensor([0.8]), frame_meta=frame_meta)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["xyxy_letterbox"], [80.0, 180.0, 240.0, 340.0])
        self.assertEqual(rows[0]["xyxy"], [200.0, 100.0, 600.0, 500.0])

    def test_postprocess_variant_output_applies_visibility_aware_floor(self):
        from scripts.eval_proposals import postprocess_variant_output

        variant_out = {
            "boxes": torch.tensor(
                [
                    [0.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                    [0.0, 1.0, 20.0, 20.0, 30.0, 30.0],
                    [0.0, 1.0, 40.0, 40.0, 50.0, 50.0],
                ],
                dtype=torch.float32,
            ),
            "scores": torch.tensor([0.05, 0.05, 0.20], dtype=torch.float32),
            "features": torch.randn(3, 4),
            "visibility_logits": torch.tensor(
                [
                    [5.0, 0.0, 0.0, 0.0, 0.0],  # low visibility
                    [0.0, 0.0, 0.0, 0.0, 5.0],  # high visibility
                    [0.0, 0.0, 0.0, 0.0, 5.0],
                ],
                dtype=torch.float32,
            ),
            "lidar_stats": torch.randn(3, 6),
        }

        filtered = postprocess_variant_output(
            variant_out,
            base_score_floor=0.08,
            lowvis_score_floor=0.03,
            lowvis_vis_score_max=0.4,
        )

        self.assertEqual(int(filtered["boxes"].shape[0]), 2)
        self.assertTrue(torch.allclose(filtered["scores"], torch.tensor([0.05, 0.20])))

    def test_postprocess_variant_output_applies_post_nms(self):
        from scripts.eval_proposals import postprocess_variant_output

        variant_out = {
            "boxes": torch.tensor(
                [
                    [0.0, 1.0, 0.0, 0.0, 10.0, 10.0],
                    [0.0, 1.0, 1.0, 1.0, 11.0, 11.0],
                    [0.0, 2.0, 1.0, 1.0, 11.0, 11.0],
                ],
                dtype=torch.float32,
            ),
            "scores": torch.tensor([0.9, 0.7, 0.6], dtype=torch.float32),
            "features": torch.randn(3, 4),
            "visibility_logits": torch.randn(3, 5),
            "lidar_stats": torch.randn(3, 6),
        }

        filtered = postprocess_variant_output(variant_out, post_nms_iou=0.5)

        self.assertEqual(int(filtered["boxes"].shape[0]), 2)
        self.assertTrue(torch.allclose(filtered["scores"], torch.tensor([0.9, 0.6])))

    def test_calibrate_variant_scores_can_reduce_detector_penalty(self):
        from scripts.eval_proposals import calibrate_variant_scores

        detector_scores = torch.tensor([0.04, 0.25], dtype=torch.float32)
        head_scores = torch.tensor([0.81, 0.64], dtype=torch.float32)

        product = calibrate_variant_scores(detector_scores, head_scores, detector_power=1.0, head_power=1.0)
        softer = calibrate_variant_scores(detector_scores, head_scores, detector_power=0.5, head_power=0.5)

        self.assertTrue(torch.allclose(product, torch.tensor([0.0324, 0.16]), atol=1e-4))
        self.assertTrue(torch.allclose(softer, torch.tensor([0.18, 0.4]), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
