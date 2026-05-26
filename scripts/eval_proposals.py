from __future__ import annotations

import argparse
import inspect
import json
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

# Allow running this script directly without installing the package.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.data.pair_dataset import PairSequenceDataset, collate_pair
from pcor.hooks import FeatureHook, find_module_by_path
from pcor.multimodal_head import ProposalMultimodalHead
from pcor.lidar_utils import LIDAR_FEATURE_DIM, unletterbox_boxes
from pcor.paths import repo_root, resolve_path
from pcor.proposals import (
    ProposalSet,
    append_proposals,
    apply_box_deltas,
    assign_proposals_to_gt,
    box_iou_xyxy,
    gt_to_proposals,
    limit_proposals_per_image,
    memory_rescue_proposals,
    proposal_nms_indices,
    packed_to_vector,
    results_to_proposals,
    visibility_bucket,
)
from pcor.runtime import resolve_device


VARIANT_SPECS = {
    "yolo_only": {"mode": "raw"},
    "yolo_image_refine": {
        "mode": "head",
        "use_lidar": False,
        "use_temporal": False,
        "disable_gate": True,
        "note": "Image ROI + geometry refine without LiDAR or temporal memory.",
    },
    "yolo_lidar_static": {"mode": "head", "use_lidar": True, "use_temporal": False, "disable_gate": True},
    "yolo_temporal_only": {"mode": "head", "use_lidar": False, "use_temporal": True, "disable_gate": False},
    "yolo_lidar_visibility": {"mode": "head", "use_lidar": True, "use_temporal": False, "disable_gate": False},
    "yolo_lidar_visibility_temporal": {"mode": "head", "use_lidar": True, "use_temporal": True, "disable_gate": False},
    "yolo_lidar_visibility_perm": {
        "mode": "head",
        "use_lidar": True,
        "use_temporal": True,
        "disable_gate": False,
        "use_permanence": True,
        "note": "Temporal rescue variant that injects a few memory proposals when detector evidence is weak.",
    },
}


def require_yolo_class():
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "Ultralytics is required for proposal extraction/evaluation.\n"
            "Install project deps first, for example:\n"
            "  pip install -r requirements.txt\n"
            f"Original import error: {exc}"
        ) from exc
    return YOLO


def build_head_any(JointHeadCls, cfg: dict):
    sig = inspect.signature(JointHeadCls.__init__)
    params = list(sig.parameters.keys())
    if len(params) == 2:
        return JointHeadCls(cfg)
    try:
        return JointHeadCls(cfg=cfg)
    except TypeError:
        return JointHeadCls(cfg)


def materialize_optional_head_layers_from_state_dict(head, state_dict: dict[str, torch.Tensor]) -> None:
    if head is None or not isinstance(state_dict, dict):
        return
    try:
        device = next(head.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    def _maybe_make(attr: str) -> None:
        weight_key = f"{attr}.weight"
        bias_key = f"{attr}.bias"
        weight = state_dict.get(weight_key)
        bias = state_dict.get(bias_key)
        if getattr(head, attr, None) is not None or not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        setattr(head, attr, nn.Linear(in_features, out_features, bias=bias is not None).to(device))

    for attr in ("proj", "img_fusion_proj", "id_head"):
        _maybe_make(attr)


def should_load_feature_yolo_from_ckpt(jcfg: dict[str, Any], proposal_source: str) -> bool:
    if proposal_source == "gt":
        return True
    return not bool(jcfg.get("freeze_yolo", False))


def load_joint_ckpt(head, model, ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if model is not None and "yolo" in ckpt and isinstance(ckpt["yolo"], dict):
            model.load_state_dict(ckpt["yolo"], strict=False)
        if head is not None:
            for k in ["proposal_head", "multimodal_head", "head", "pcor"]:
                if k in ckpt and isinstance(ckpt[k], dict):
                    materialize_optional_head_layers_from_state_dict(head, ckpt[k])
                    head.load_state_dict(ckpt[k], strict=False)
                    return
        try:
            if head is not None:
                materialize_optional_head_layers_from_state_dict(head, ckpt)
                head.load_state_dict(ckpt, strict=False)
        except Exception:
            return


def maybe_reset_detect_head(model, data_nc: int | None, device: torch.device):
    if data_nc is None:
        return model

    det_module = None
    model_nc = None
    for module in model.modules():
        if getattr(module, "__class__", None) and module.__class__.__name__.lower() == "detect" and hasattr(module, "nc"):
            det_module = module
            model_nc = int(module.nc)
            break

    if det_module is None or model_nc is None or model_nc == data_nc:
        return model

    from ultralytics.nn.modules.head import Detect

    ch = tuple(m[0].conv.in_channels for m in det_module.cv2)
    new_det = Detect(
        nc=data_nc,
        reg_max=det_module.reg_max,
        end2end=getattr(det_module, "end2end", False),
        ch=ch,
    )
    new_det.cv2.load_state_dict(det_module.cv2.state_dict(), strict=False)
    if hasattr(det_module, "dfl"):
        try:
            new_det.dfl.load_state_dict(det_module.dfl.state_dict(), strict=False)
        except Exception:
            pass
    if hasattr(det_module, "stride"):
        new_det.stride = det_module.stride
    for attr in ("f", "i", "type", "np"):
        if hasattr(det_module, attr):
            setattr(new_det, attr, getattr(det_module, attr))
    if hasattr(model, "model") and len(model.model) > 0:
        model.model[-1] = new_det.to(device)
    model.nc = data_nc
    return model


def gather_lidar_stats(
    proposals: ProposalSet,
    frame_meta: dict | None,
    lidar_points: torch.Tensor | None,
    lidar_uv: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    from pcor.lidar_utils import extract_proposal_lidar_stats_from_projected

    if len(proposals) == 0:
        return torch.zeros((0, LIDAR_FEATURE_DIM), dtype=torch.float32, device=device)
    return extract_proposal_lidar_stats_from_projected(
        proposals.boxes[:, 2:6],
        frame_meta=frame_meta,
        points_cam=lidar_points.to(device) if lidar_points is not None else None,
        uv=lidar_uv.to(device) if lidar_uv is not None else None,
    ).to(device)


def localize_rows(packed: torch.Tensor | None, batch_index: int) -> torch.Tensor | None:
    if packed is None or packed.numel() == 0:
        return None
    rows = packed[packed[:, 0].long() == batch_index][:, 1].long()
    return rows if rows.numel() > 0 else torch.zeros((0,), dtype=torch.long, device=packed.device)


def frame_from_batch(batch: dict, prefix: str, batch_index: int, device: torch.device) -> dict:
    img = batch[f"img{prefix}"][batch_index : batch_index + 1].to(device)
    gt = batch[f"gt{prefix}"][batch[f"gt{prefix}"][:, 0].long() == batch_index].clone().to(device)
    if gt.numel() > 0:
        gt[:, 0] = 0
    return {
        "img": img,
        "gt": gt,
        "ids": localize_rows(batch.get(f"ids{prefix}"), batch_index),
        "vis": localize_rows(batch.get(f"vis{prefix}"), batch_index),
        "meta": (batch.get(f"meta{prefix}") or [None])[batch_index],
        "lidar": (batch.get(f"lidar{prefix}") or [None])[batch_index],
        "lidar_uv": (batch.get(f"lidar_uv{prefix}") or [None])[batch_index],
        "key": (batch.get(f"key{prefix}") or [""])[batch_index],
    }


def detector_results_to_proposals(
    detector_yolo: Any,
    img: torch.Tensor,
    device_str: str,
    det_conf: float,
    det_iou: float,
    device: torch.device,
    *,
    max_props_per_image: int = 0,
) -> ProposalSet:
    results = detector_yolo.predict(source=img, verbose=False, device=device_str, conf=det_conf, iou=det_iou)
    return limit_proposals_per_image(results_to_proposals(results, device), max_per_image=max_props_per_image)


def predict_proposals(
    detector_yolo: Any,
    feature_model,
    hook: FeatureHook,
    img: torch.Tensor,
    gt: torch.Tensor,
    proposal_source: str,
    device_str: str,
    det_conf: float,
    det_iou: float,
    device: torch.device,
    max_props_per_image: int = 0,
) -> tuple[ProposalSet, torch.Tensor]:
    if proposal_source == "detector":
        # Keep detector proposal generation independent from the hooked feature model.
        # Ultralytics predictor initialization is stateful; reusing the same instance for
        # both direct `model(...)` calls and `yolo.predict(...)` can collapse proposals to 0.
        proposals = detector_results_to_proposals(
            detector_yolo,
            img,
            device_str,
            det_conf,
            det_iou,
            device,
            max_props_per_image=max_props_per_image,
        )
        with torch.no_grad():
            _ = feature_model(img)
        feat = hook.feat
        if feat is None:
            raise RuntimeError("Feature hook returned None during detector proposal extraction.")
        return proposals, feat
    with torch.no_grad():
        _ = feature_model(img)
    feat = hook.feat
    if feat is None:
        raise RuntimeError("Feature hook returned None during GT proposal extraction.")
    return gt_to_proposals(gt), feat


def average_precision(records: list[tuple[float, int]], gt_count: int) -> float:
    if gt_count <= 0 or len(records) == 0:
        return 0.0
    ordered = sorted(records, key=lambda x: x[0], reverse=True)
    tps = torch.tensor([float(tp) for _, tp in ordered], dtype=torch.float32)
    fps = 1.0 - tps
    tps = torch.cumsum(tps, dim=0)
    fps = torch.cumsum(fps, dim=0)
    recall = tps / max(1.0, float(gt_count))
    precision = tps / torch.clamp(tps + fps, min=1e-9)
    mrec = torch.cat([torch.tensor([0.0]), recall, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precision, torch.tensor([0.0])])
    for i in range(mpre.numel() - 1, 0, -1):
        mpre[i - 1] = torch.maximum(mpre[i - 1], mpre[i])
    idx = torch.where(mrec[1:] != mrec[:-1])[0]
    return float(torch.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).item())


def match_predictions(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_cls: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_cls: torch.Tensor,
    iou_thres: float,
) -> tuple[list[tuple[float, int]], dict[int, int], set[int]]:
    records: list[tuple[float, int]] = []
    matches: dict[int, int] = {}
    matched_gt: set[int] = set()
    if pred_boxes.numel() == 0:
        return records, matches, matched_gt

    order = torch.argsort(pred_scores, descending=True)
    iou = box_iou_xyxy(pred_boxes, gt_boxes) if gt_boxes.numel() > 0 else pred_boxes.new_zeros((pred_boxes.shape[0], 0))
    for pred_idx in order.tolist():
        best_gt = -1
        best_iou = 0.0
        for gt_idx in range(gt_boxes.shape[0]):
            if gt_idx in matched_gt:
                continue
            if int(pred_cls[pred_idx].item()) != int(gt_cls[gt_idx].item()):
                continue
            score = float(iou[pred_idx, gt_idx].item())
            if score > best_iou:
                best_iou = score
                best_gt = gt_idx
        is_tp = int(best_gt >= 0 and best_iou >= iou_thres)
        if is_tp:
            matched_gt.add(best_gt)
            matches[pred_idx] = best_gt
        records.append((float(pred_scores[pred_idx].item()), is_tp))
    return records, matches, matched_gt


@dataclass
class MetricAccumulator:
    records: list[tuple[float, int]]
    gt_total: int = 0
    proposal_total: int = 0
    matched_gt: int = 0
    matched_proposal: int = 0

    def add_frame(self, pred_boxes: torch.Tensor, pred_scores: torch.Tensor, pred_cls: torch.Tensor, gt_boxes: torch.Tensor, gt_cls: torch.Tensor, iou_thres: float) -> tuple[dict[int, int], set[int]]:
        self.gt_total += int(gt_boxes.shape[0])
        self.proposal_total += int(pred_boxes.shape[0])
        records, matches, matched_gt = match_predictions(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, iou_thres)
        self.records.extend(records)
        self.matched_gt += len(matched_gt)
        self.matched_proposal += sum(tp for _, tp in records)
        return matches, matched_gt

    def summary(self) -> dict[str, float | int]:
        precision = float(self.matched_proposal) / max(1, self.proposal_total)
        recall = float(self.matched_gt) / max(1, self.gt_total)
        return {
            "gt_total": self.gt_total,
            "proposal_total": self.proposal_total,
            "matched_gt": self.matched_gt,
            "matched_proposal": self.matched_proposal,
            "precision": precision,
            "recall": recall,
            "proposal_recall": recall,
            "ap50": average_precision(self.records, self.gt_total),
        }


def build_inference_history(
    current_boxes: torch.Tensor,
    current_cls: torch.Tensor,
    memory_slots: deque[dict[str, torch.Tensor]],
    history_len: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if current_boxes.numel() == 0 or history_len <= 0 or len(memory_slots) == 0:
        return None, None
    feat_dim = int(memory_slots[0]["features"].shape[1])
    history = current_boxes.new_zeros((current_boxes.shape[0], history_len, feat_dim))
    mask = torch.zeros((current_boxes.shape[0], history_len), dtype=torch.bool, device=current_boxes.device)
    centers_cur = 0.5 * (current_boxes[:, 0:2] + current_boxes[:, 2:4])

    for slot_idx, slot in enumerate(list(memory_slots)[:history_len]):
        prev_slot_boxes = slot["boxes"].to(current_boxes.device)
        prev_boxes = prev_slot_boxes[:, 2:6]
        prev_cls = prev_slot_boxes[:, 1].long()
        prev_feat = slot["features"].to(current_boxes.device)
        if prev_boxes.numel() == 0:
            continue
        iou = box_iou_xyxy(current_boxes, prev_boxes)
        centers_prev = 0.5 * (prev_boxes[:, 0:2] + prev_boxes[:, 2:4])
        dist = torch.cdist(centers_cur, centers_prev, p=2.0)
        score = iou - 0.0025 * dist
        cls_mismatch = prev_cls.unsqueeze(0) != current_cls.unsqueeze(1)
        score[cls_mismatch] = -1e9
        best_score, best_idx = score.max(dim=1)
        valid = best_score > 0.0
        if valid.any():
            history[valid, slot_idx] = prev_feat[best_idx[valid]]
            mask[valid, slot_idx] = True
    return history, mask


def update_memory(
    memory_bank: dict[str, deque[dict[str, torch.Tensor]]],
    scene_key: str,
    variant_name: str,
    boxes: torch.Tensor,
    features: torch.Tensor,
    history_len: int,
    *,
    scores: torch.Tensor | None = None,
    survival_logits: torch.Tensor | None = None,
    memory_boxes: torch.Tensor | None = None,
    store_score_floor: float = 0.0,
    store_survival_floor: float = 0.0,
    max_store_per_frame: int = 0,
) -> None:
    if history_len <= 0:
        return
    key = f"{variant_name}:{scene_key}"
    bank = memory_bank.setdefault(key, deque(maxlen=history_len))
    if boxes.numel() == 0:
        bank.appendleft({"boxes": boxes.detach().cpu(), "features": features.detach().cpu()})
        return

    keep = torch.ones((boxes.shape[0],), dtype=torch.bool, device=boxes.device)
    if scores is not None and scores.numel() > 0 and store_score_floor > 0.0:
        keep &= scores.to(boxes.device).view(-1) >= float(store_score_floor)
    survival_scores = None
    if survival_logits is not None and survival_logits.numel() > 0:
        survival_scores = torch.sigmoid(survival_logits.to(boxes.device).view(-1))
        if store_survival_floor > 0.0:
            keep &= survival_scores >= float(store_survival_floor)
    if keep.dtype == torch.bool:
        keep_idx = torch.where(keep)[0]
    else:
        keep_idx = keep
    if max_store_per_frame > 0 and keep_idx.numel() > max_store_per_frame:
        rank_scores = scores.to(boxes.device).view(-1) if scores is not None and scores.numel() > 0 else torch.ones((boxes.shape[0],), device=boxes.device)
        order = torch.argsort(rank_scores[keep_idx], descending=True)[:max_store_per_frame]
        keep_idx = keep_idx[order]

    slot_boxes = memory_boxes if memory_boxes is not None and memory_boxes.numel() > 0 else boxes
    slot = {
        "boxes": slot_boxes[keep_idx].detach().cpu(),
        "features": features[keep_idx].detach().cpu(),
    }
    if scores is not None and scores.numel() > 0:
        slot["scores"] = scores[keep_idx].detach().cpu()
    if survival_scores is not None and survival_scores.numel() > 0:
        slot["survival_scores"] = survival_scores[keep_idx].detach().cpu()
    if memory_boxes is not None and memory_boxes.numel() > 0:
        slot["memory_boxes"] = memory_boxes[keep_idx].detach().cpu()
    bank.appendleft(slot)


def make_variant_output(
    variant_name: str,
    proposals: ProposalSet,
    feat: torch.Tensor,
    head: ProposalMultimodalHead | None,
    lidar_stats: torch.Tensor,
    memory_bank: dict[str, deque[dict[str, torch.Tensor]]],
    scene_key: str,
    history_len: int,
    permanence_cfg: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    spec = VARIANT_SPECS[variant_name]
    if spec["mode"] == "raw":
        boxes = proposals.boxes.clone()
        scores = proposals.scores.clone()
        fusion_dim = int(getattr(head, "fusion_dim", 0))
        features = torch.zeros((len(proposals), fusion_dim), dtype=torch.float32, device=proposals.device)
        return {
            "boxes": boxes,
            "scores": scores,
            "detector_scores": scores,
            "head_scores": scores.new_ones(scores.shape),
            "features": features,
            "visibility_logits": torch.zeros((len(proposals), 5), device=proposals.device),
        }

    if head is None:
        raise RuntimeError(f"Variant '{variant_name}' requires a proposal head checkpoint, but --ckpt was not provided.")

    memory_rescue_count = 0
    if spec.get("use_permanence", False):
        pcfg = permanence_cfg or {}
        slots = memory_bank.get(f"{variant_name}:{scene_key}", deque())
        rescue = memory_rescue_proposals(
            proposals,
            slots,
            max_per_image=int(pcfg.get("max_rescue_per_image", 2)),
            suppress_iou=float(pcfg.get("suppress_iou", 0.35)),
            suppress_score_floor=float(pcfg.get("suppress_score_floor", 0.05)),
            min_score=float(pcfg.get("min_score", 0.02)),
            score_decay=float(pcfg.get("score_decay", 0.75)),
            max_age=int(pcfg.get("max_age", history_len)),
            nms_iou=float(pcfg.get("nms_iou", 0.5)),
        )
        memory_rescue_count = len(rescue)
        if memory_rescue_count > 0:
            proposals = append_proposals(proposals, rescue)
            pad = lidar_stats.new_zeros((memory_rescue_count, lidar_stats.shape[1])) if lidar_stats.numel() > 0 else feat.new_zeros((memory_rescue_count, LIDAR_FEATURE_DIM))
            lidar_stats = torch.cat([lidar_stats, pad], dim=0) if lidar_stats.numel() > 0 else pad

    history = None
    history_mask = None
    if spec.get("use_temporal", False):
        slots = memory_bank.get(f"{variant_name}:{scene_key}", deque())
        if len(slots) > 0:
            history, history_mask = build_inference_history(
                proposals.boxes[:, 2:6],
                proposals.boxes[:, 1].long(),
                slots,
                history_len=history_len,
            )
            if history is not None:
                history = history.to(proposals.device)
                history_mask = history_mask.to(proposals.device)

    out = head.multimodal_forward(
        feat,
        proposals.boxes,
        proposal_scores=proposals.scores,
        lidar_stats=lidar_stats,
        history=history,
        history_mask=history_mask,
        use_lidar=bool(spec.get("use_lidar", False)),
        use_temporal=bool(spec.get("use_temporal", False)),
        disable_gate=bool(spec.get("disable_gate", False)),
    )
    refined_boxes = proposals.boxes.clone()
    refined_boxes[:, 2:6] = apply_box_deltas(proposals.boxes[:, 2:6], out["box_deltas"])
    refined_boxes[:, 2:6] = refined_boxes[:, 2:6].clamp(min=0.0)
    next_boxes = proposals.boxes.clone()
    next_boxes[:, 2:6] = apply_box_deltas(proposals.boxes[:, 2:6], out["next_box_deltas"])
    next_boxes[:, 2:6] = next_boxes[:, 2:6].clamp(min=0.0)
    head_scores = torch.sigmoid(out["score_logits"])
    refined_scores = head_scores * proposals.scores
    return {
        "boxes": refined_boxes,
        "scores": refined_scores,
        "detector_scores": proposals.scores.clone(),
        "head_scores": head_scores,
        "features": out["refined_features"],
        "visibility_logits": out["visibility_logits"],
        "survival_logits": out["survival_logits"],
        "next_boxes": next_boxes,
        "memory_rescue_count": torch.tensor(memory_rescue_count, device=proposals.device),
        "lidar_stats": lidar_stats,
    }


def calibrate_variant_scores(
    detector_scores: torch.Tensor,
    head_scores: torch.Tensor,
    *,
    detector_power: float = 1.0,
    head_power: float = 1.0,
) -> torch.Tensor:
    if detector_scores.numel() == 0:
        return detector_scores
    det = detector_scores.clamp(min=1e-6).pow(float(detector_power))
    head = head_scores.clamp(min=1e-6).pow(float(head_power))
    return det * head


def visibility_scores_from_logits(visibility_logits: torch.Tensor) -> torch.Tensor:
    if visibility_logits.numel() == 0:
        return visibility_logits.new_zeros((0,))
    levels = torch.linspace(
        0.0,
        1.0,
        steps=max(1, int(visibility_logits.shape[1])),
        device=visibility_logits.device,
        dtype=visibility_logits.dtype,
    )
    vis_probs = torch.softmax(visibility_logits, dim=1)
    return (vis_probs * levels.unsqueeze(0)).sum(dim=1)


def select_variant_rows(variant_out: dict[str, torch.Tensor], keep: torch.Tensor) -> dict[str, torch.Tensor]:
    if keep.dtype == torch.bool:
        keep = torch.where(keep)[0]
    row_count = int(variant_out["boxes"].shape[0])
    filtered: dict[str, torch.Tensor] = {}
    for key, value in variant_out.items():
        if torch.is_tensor(value) and value.ndim >= 1 and int(value.shape[0]) == row_count:
            filtered[key] = value[keep]
        else:
            filtered[key] = value
    return filtered


def postprocess_variant_output(
    variant_out: dict[str, torch.Tensor],
    *,
    score_detector_power: float = 1.0,
    score_head_power: float = 1.0,
    base_score_floor: float = 0.0,
    lowvis_score_floor: float | None = None,
    lowvis_vis_score_max: float = -1.0,
    post_nms_iou: float = 0.0,
    post_max_per_image: int = 0,
) -> dict[str, torch.Tensor]:
    row_count = int(variant_out["boxes"].shape[0])
    if row_count == 0:
        return variant_out

    detector_scores = variant_out.get("detector_scores")
    head_scores = variant_out.get("head_scores")
    if detector_scores is not None and head_scores is not None:
        variant_out = dict(variant_out)
        variant_out["scores"] = calibrate_variant_scores(
            detector_scores=detector_scores,
            head_scores=head_scores,
            detector_power=score_detector_power,
            head_power=score_head_power,
        )

    lowvis_score_floor = base_score_floor if lowvis_score_floor is None else float(lowvis_score_floor)
    keep = torch.ones((row_count,), dtype=torch.bool, device=variant_out["boxes"].device)
    if base_score_floor > 0.0 or lowvis_score_floor > 0.0:
        thresholds = torch.full(
            (row_count,),
            float(base_score_floor),
            dtype=variant_out["scores"].dtype,
            device=variant_out["scores"].device,
        )
        visibility_logits = variant_out.get("visibility_logits")
        if (
            visibility_logits is not None
            and visibility_logits.numel() > 0
            and lowvis_vis_score_max >= 0.0
            and lowvis_score_floor < base_score_floor
        ):
            vis_scores = visibility_scores_from_logits(visibility_logits)
            lowvis_mask = vis_scores <= float(lowvis_vis_score_max)
            thresholds = torch.where(
                lowvis_mask,
                thresholds.new_full((row_count,), float(lowvis_score_floor)),
                thresholds,
            )
        keep &= variant_out["scores"] >= thresholds
        variant_out = select_variant_rows(variant_out, keep)

    if int(variant_out["boxes"].shape[0]) == 0:
        return variant_out

    if post_nms_iou > 0.0 or post_max_per_image > 0:
        keep_idx = proposal_nms_indices(
            ProposalSet(boxes=variant_out["boxes"], scores=variant_out["scores"]),
            iou_threshold=float(post_nms_iou),
            max_per_image=int(post_max_per_image),
        )
        variant_out = select_variant_rows(variant_out, keep_idx)
    return variant_out


def summarize_frame_metrics(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_cls: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_cls: torch.Tensor,
    iou_thres: float,
) -> tuple[dict[str, float | int], list[int], list[dict[str, int]]]:
    records, matches, matched_gt = match_predictions(
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        pred_cls=pred_cls,
        gt_boxes=gt_boxes,
        gt_cls=gt_cls,
        iou_thres=iou_thres,
    )
    matched_prop = int(sum(tp for _, tp in records))
    proposal_total = int(pred_boxes.shape[0])
    gt_total = int(gt_boxes.shape[0])
    precision = float(matched_prop) / max(1, proposal_total)
    recall = float(len(matched_gt)) / max(1, gt_total)
    return (
        {
            "gt_total": gt_total,
            "proposal_total": proposal_total,
            "matched_gt": int(len(matched_gt)),
            "matched_proposal": matched_prop,
            "precision": precision,
            "recall": recall,
            "proposal_recall": recall,
        },
        sorted(int(i) for i in matched_gt),
        [{"pred_idx": int(pred_idx), "gt_idx": int(gt_idx)} for pred_idx, gt_idx in sorted(matches.items())],
    )


def boxes_to_frame_dump_xyxy(boxes_xyxy: torch.Tensor, frame_meta: dict[str, Any] | None) -> torch.Tensor:
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy.clone()
    if not frame_meta:
        return boxes_xyxy.clone()
    return unletterbox_boxes(boxes_xyxy, frame_meta)


def tensor_boxes_to_records(
    boxes: torch.Tensor,
    scores: torch.Tensor | None = None,
    frame_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dump_xyxy = None
    if boxes.shape[1] >= 6:
        dump_xyxy = boxes_to_frame_dump_xyxy(boxes[:, 2:6], frame_meta).detach().cpu()
        raw_xyxy = boxes[:, 2:6].detach().cpu()
    else:
        raw_xyxy = None
    for idx in range(int(boxes.shape[0])):
        row = {
            "index": idx,
            "cls": int(boxes[idx, 1].item()) if boxes.shape[1] >= 2 else -1,
            "xyxy": [float(v) for v in dump_xyxy[idx].tolist()] if dump_xyxy is not None else [],
        }
        if raw_xyxy is not None and frame_meta is not None:
            row["xyxy_letterbox"] = [float(v) for v in raw_xyxy[idx].tolist()]
        if scores is not None and idx < int(scores.shape[0]):
            row["score"] = float(scores[idx].item())
        rows.append(row)
    return rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_cfg", required=True)
    ap.add_argument("--joint_cfg", required=True)
    ap.add_argument("--ckpt", default="", help="proposal-head checkpoint; optional for raw-only variants such as yolo_only")
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--yolo_weights", default="yolo12n.pt")
    ap.add_argument("--yolo_data", default="configs/yolo_dataset.yaml")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--det_conf", type=float, default=0.25)
    ap.add_argument("--det_iou", type=float, default=0.7)
    ap.add_argument("--assign_iou", type=float, default=0.5)
    ap.add_argument("--proposal_source", choices=["detector", "gt"], default="")
    ap.add_argument("--hook", default="", help="override feature_hook.module_path (e.g. model.15)")
    ap.add_argument("--max_pairs", type=int, default=-1, help="limit number of image pairs for quick eval")
    ap.add_argument("--history_len", type=int, default=-1)
    ap.add_argument("--variants", default="yolo_only,yolo_image_refine,yolo_lidar_static,yolo_temporal_only,yolo_lidar_visibility,yolo_lidar_visibility_temporal")
    ap.add_argument("--out_json", default="runs_multimodal/proposal_eval.json")
    ap.add_argument("--frames_json", default="", help="optional per-frame dump for case mining/visualization")
    args = ap.parse_args()

    root = repo_root()
    dcfg_path = resolve_path(args.dataset_cfg, root)
    jcfg_path = resolve_path(args.joint_cfg, root)
    dcfg = yaml.safe_load(dcfg_path.read_text(encoding="utf-8"))
    jcfg = yaml.safe_load(jcfg_path.read_text(encoding="utf-8"))
    proposal_source = args.proposal_source or str(jcfg.get("evaluation", {}).get("main_box_source", "detector"))
    if proposal_source not in {"detector", "gt"}:
        raise RuntimeError(f"Unsupported proposal_source={proposal_source!r}")

    variant_names = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variant_names if v not in VARIANT_SPECS]
    if unknown:
        raise RuntimeError(f"Unsupported variants: {unknown}")
    requires_head = any(VARIANT_SPECS[v]["mode"] != "raw" for v in variant_names)
    if requires_head and not args.ckpt:
        raise RuntimeError("Head-based variants require --ckpt. For Phase 2 YOLO-only eval, use --variants yolo_only.")

    imgsz = int(jcfg.get("imgsz", 640))
    history_len = args.history_len if args.history_len > 0 else int(jcfg.get("temporal_memory", {}).get("length", 1))
    eval_cfg = dict(jcfg.get("evaluation", {}) or {})
    head_det_conf = float(eval_cfg.get("head_det_conf", args.det_conf))
    head_det_iou = float(eval_cfg.get("head_det_iou", args.det_iou))
    head_max_per_image = int(eval_cfg.get("head_max_per_image", 0))
    head_post_score_floor = float(eval_cfg.get("head_post_score_floor", 0.0))
    head_post_lowvis_score_floor = float(eval_cfg.get("head_post_lowvis_score_floor", head_post_score_floor))
    head_post_lowvis_vis_score_max = float(eval_cfg.get("head_post_lowvis_vis_score_max", -1.0))
    head_post_nms_iou = float(eval_cfg.get("head_post_nms_iou", 0.0))
    head_post_max_per_image = int(eval_cfg.get("head_post_max_per_image", 0))
    head_score_detector_power = float(eval_cfg.get("head_score_detector_power", 1.0))
    head_score_head_power = float(eval_cfg.get("head_score_head_power", 1.0))
    permanence_cfg = dict(jcfg.get("permanence", {}) or {})

    base_root = resolve_path(dcfg["root"], root) if dcfg.get("root") else None

    def _resolve_dataset_root(p: str | None) -> Path | None:
        if not p:
            return None
        return resolve_path(p, base_root or root)

    ds_root = (_resolve_dataset_root(dcfg.get("train_root")) if args.split == "train" else _resolve_dataset_root(dcfg.get("val_root"))) or base_root
    if ds_root is None:
        raise RuntimeError("dataset_cfg must contain train_root/val_root or root")
    member_index_db = dcfg.get("member_index_db")

    ds = PairSequenceDataset(
        root=str(ds_root),
        images_subdir=dcfg.get("images_subdir", "images"),
        labels_subdir=dcfg.get("labels_subdir", "labels"),
        ids_subdir=dcfg.get("ids_subdir", "ids"),
        visibility_subdir=dcfg.get("visibility_subdir"),
        meta_subdir=dcfg.get("meta_subdir"),
        sensor_root=dcfg.get("sensor_root", None) or None,
        member_index_db=str(resolve_path(member_index_db, root)) if member_index_db else None,
        load_lidar=bool(dcfg.get("load_lidar", False)),
        lidar_num_sweeps=int(dcfg.get("lidar_num_sweeps", 1)),
        imgsz=imgsz,
        img_exts=dcfg.get("img_exts", [".jpg", ".jpeg", ".png"]),
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pair,
        pin_memory=True,
    )

    device_str = resolve_device(args.device)
    device = torch.device(device_str)

    data_nc = None
    yolo_data_path = resolve_path(args.yolo_data, root)
    if yolo_data_path.exists():
        try:
            yolo_data = yaml.safe_load(yolo_data_path.read_text(encoding="utf-8"))
            if isinstance(yolo_data, dict):
                if "nc" in yolo_data:
                    data_nc = int(yolo_data["nc"])
                elif "names" in yolo_data and isinstance(yolo_data["names"], (list, dict)):
                    data_nc = len(yolo_data["names"])
        except Exception:
            data_nc = None

    YOLO = require_yolo_class()
    yolo_weights = resolve_path(args.yolo_weights, root)
    detector_yolo = YOLO(str(yolo_weights))
    detector_model = maybe_reset_detect_head(detector_yolo.model.to(device), data_nc, device).eval()

    feature_model = detector_model
    if proposal_source == "detector":
        feature_yolo = YOLO(str(yolo_weights))
        feature_model = maybe_reset_detect_head(feature_yolo.model.to(device), data_nc, device).eval()

    hook_path = args.hook or jcfg.get("feature_hook", {}).get("module_path", "model.15")
    hook_module = find_module_by_path(feature_model, hook_path)
    hook = FeatureHook(hook_module)

    head = None
    if requires_head:
        head = build_head_any(ProposalMultimodalHead, jcfg).to(device).eval()
    if args.ckpt:
        # Keep detector proposals tied to the explicit --yolo_weights checkpoint.
        # Loading the joint ckpt's YOLO state into the proposal detector before its
        # first Ultralytics `predict()` call can collapse detector outputs to zero.
        if requires_head or proposal_source == "gt":
            model_for_ckpt = feature_model if should_load_feature_yolo_from_ckpt(jcfg, proposal_source) else None
            load_joint_ckpt(head, model_for_ckpt, args.ckpt)

    _ = feature_model(torch.zeros(1, 3, imgsz, imgsz, device=device))
    if hook.feat is None:
        raise RuntimeError(f"Hook '{hook_path}' did not capture features. Try model.14/15/17/18/20")

    metrics = {name: MetricAccumulator(records=[]) for name in variant_names}
    bucket_metrics = {name: {} for name in variant_names}
    memory_bank: dict[str, deque[dict[str, torch.Tensor]]] = {}
    seen_keys: set[str] = set()
    failure = {
        "missed_gt_full": 0,
        "proposal_recall_insufficient": 0,
        "lidar_too_sparse": 0,
        "visibility_misclassified": 0,
        "temporal_drift": 0,
    }
    processed_pairs = 0
    frame_records: list[dict[str, Any]] = []

    def get_bucket_acc(variant: str, bucket: str) -> MetricAccumulator:
        acc = bucket_metrics[variant].get(bucket)
        if acc is None:
            acc = MetricAccumulator(records=[])
            bucket_metrics[variant][bucket] = acc
        return acc

    for batch in dl:
        for prefix in ("0", "1"):
            frame_count = batch[f"img{prefix}"].shape[0]
            for bi in range(frame_count):
                frame = frame_from_batch(batch, prefix, bi, device)
                if frame["key"] in seen_keys:
                    continue
                seen_keys.add(frame["key"])

                proposals, feat = predict_proposals(
                    detector_yolo=detector_yolo,
                    feature_model=feature_model,
                    hook=hook,
                    img=frame["img"],
                    gt=frame["gt"],
                    proposal_source=proposal_source,
                    device_str=device_str,
                    det_conf=args.det_conf,
                    det_iou=args.det_iou,
                    device=device,
                    max_props_per_image=0,
                )
                head_proposals = proposals
                if proposal_source == "detector" and requires_head:
                    needs_head_recall_pass = (
                        head_det_conf != args.det_conf
                        or head_det_iou != args.det_iou
                        or head_max_per_image > 0
                    )
                    if needs_head_recall_pass:
                        head_proposals = detector_results_to_proposals(
                            detector_yolo=detector_yolo,
                            img=frame["img"],
                            device_str=device_str,
                            det_conf=head_det_conf,
                            det_iou=head_det_iou,
                            device=device,
                            max_props_per_image=head_max_per_image,
                        )
                lidar_stats = gather_lidar_stats(head_proposals, frame["meta"], frame["lidar"], frame["lidar_uv"], device)
                scene_key = Path(frame["key"]).parent.parent.name if frame["key"] else "unknown_scene"

                gt_vis = frame["vis"] if frame["vis"] is not None else torch.zeros((frame["gt"].shape[0],), dtype=torch.long, device=device)
                gt_ids = frame["ids"] if frame["ids"] is not None else torch.full((frame["gt"].shape[0],), -1, dtype=torch.long, device=device)
                assign, _ = assign_proposals_to_gt(head_proposals, frame["gt"], gt_ids, gt_vis, batch_size=1, iou_thres=args.assign_iou)

                variant_outputs: dict[str, dict[str, torch.Tensor]] = {}
                frame_record = None
                if args.frames_json:
                    gt_dump_xyxy = boxes_to_frame_dump_xyxy(frame["gt"][:, 2:6], frame["meta"]).detach().cpu()
                    frame_record = {
                        "key": frame["key"],
                        "image_path": str(Path(frame["key"]).resolve()) if frame["key"] else "",
                        "scene_name": scene_key,
                        "gt_count": int(frame["gt"].shape[0]),
                        "box_space": "original" if frame["meta"] is not None else "letterbox",
                        "gt": [],
                        "variants": {},
                    }
                    if frame["meta"] is not None:
                        frame_record["letterbox"] = {
                            "scale": float(frame["meta"].get("letterbox_scale", 1.0)),
                            "pad": [float(v) for v in frame["meta"].get("letterbox_pad", [0.0, 0.0])],
                            "orig_size": [int(v) for v in frame["meta"].get("orig_size", frame["meta"].get("image_size", [0, 0]))[:2]],
                            "imgsz": int(frame["meta"].get("imgsz", imgsz)),
                        }
                    for gt_idx in range(int(frame["gt"].shape[0])):
                        vis_token = int(gt_vis[gt_idx].item()) if gt_idx < int(gt_vis.shape[0]) else -1
                        frame_record["gt"].append(
                            {
                                "index": gt_idx,
                                "cls": int(frame["gt"][gt_idx, 1].item()),
                                "xyxy": [float(v) for v in gt_dump_xyxy[gt_idx].tolist()],
                                "visibility_token": vis_token,
                                "visibility_bucket": visibility_bucket(vis_token),
                            }
                        )
                        if frame["meta"] is not None:
                            frame_record["gt"][-1]["xyxy_letterbox"] = [float(v) for v in frame["gt"][gt_idx, 2:6].tolist()]
                for variant in variant_names:
                    variant_out = make_variant_output(
                        variant_name=variant,
                        proposals=proposals if VARIANT_SPECS[variant]["mode"] == "raw" else head_proposals,
                        feat=feat,
                        head=head,
                        lidar_stats=lidar_stats,
                        memory_bank=memory_bank,
                        scene_key=scene_key,
                        history_len=history_len,
                        permanence_cfg=permanence_cfg,
                    )
                    if VARIANT_SPECS[variant]["mode"] != "raw":
                        variant_out = postprocess_variant_output(
                            variant_out,
                            score_detector_power=head_score_detector_power,
                            score_head_power=head_score_head_power,
                            base_score_floor=head_post_score_floor,
                            lowvis_score_floor=head_post_lowvis_score_floor,
                            lowvis_vis_score_max=head_post_lowvis_vis_score_max,
                            post_nms_iou=head_post_nms_iou,
                            post_max_per_image=head_post_max_per_image,
                        )
                    variant_outputs[variant] = variant_out
                    update_memory(
                        memory_bank,
                        scene_key,
                        variant,
                        variant_out["boxes"],
                        variant_out["features"],
                        history_len=history_len,
                        scores=variant_out.get("scores"),
                        survival_logits=variant_out.get("survival_logits"),
                        memory_boxes=variant_out.get("next_boxes") if VARIANT_SPECS[variant].get("use_permanence", False) else None,
                        store_score_floor=float(permanence_cfg.get("store_score_floor", 0.0)) if VARIANT_SPECS[variant].get("use_permanence", False) else 0.0,
                        store_survival_floor=float(permanence_cfg.get("store_survival_floor", 0.0)) if VARIANT_SPECS[variant].get("use_permanence", False) else 0.0,
                        max_store_per_frame=int(permanence_cfg.get("max_store_per_frame", 0)) if VARIANT_SPECS[variant].get("use_permanence", False) else 0,
                    )

                    pred_boxes = variant_out["boxes"][:, 2:6]
                    pred_scores = variant_out["scores"]
                    pred_cls = variant_out["boxes"][:, 1].long()
                    gt_boxes = frame["gt"][:, 2:6]
                    gt_cls = frame["gt"][:, 1].long()
                    metrics[variant].add_frame(pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, args.assign_iou)
                    if frame_record is not None:
                        frame_metrics, matched_gt_indices, matches = summarize_frame_metrics(
                            pred_boxes=pred_boxes,
                            pred_scores=pred_scores,
                            pred_cls=pred_cls,
                            gt_boxes=gt_boxes,
                            gt_cls=gt_cls,
                            iou_thres=args.assign_iou,
                        )
                        frame_record["variants"][variant] = {
                            "metrics": frame_metrics,
                            "matched_gt_indices": matched_gt_indices,
                            "matches": matches,
                            "predictions": tensor_boxes_to_records(variant_out["boxes"], pred_scores, frame["meta"]),
                        }
                        rescue_count = variant_out.get("memory_rescue_count")
                        if torch.is_tensor(rescue_count):
                            frame_record["variants"][variant]["memory_rescue_count"] = int(rescue_count.item())

                    for token in sorted(set(gt_vis.tolist()) if gt_vis.numel() > 0 else [-1]):
                        bucket = visibility_bucket(int(token))
                        mask = gt_vis == token
                        gt_box_bucket = gt_boxes[mask]
                        gt_cls_bucket = gt_cls[mask]
                        get_bucket_acc(variant, bucket).add_frame(pred_boxes, pred_scores, pred_cls, gt_box_bucket, gt_cls_bucket, args.assign_iou)

                if frame_record is not None:
                    frame_records.append(frame_record)

                full_name = (
                    "yolo_lidar_visibility_perm"
                    if "yolo_lidar_visibility_perm" in variant_outputs
                    else "yolo_lidar_visibility_temporal"
                    if "yolo_lidar_visibility_temporal" in variant_outputs
                    else variant_names[-1]
                )
                full_output = variant_outputs[full_name]
                _, full_matches, full_matched_gt = match_predictions(
                    full_output["boxes"][:, 2:6],
                    full_output["scores"],
                    full_output["boxes"][:, 1].long(),
                    frame["gt"][:, 2:6],
                    frame["gt"][:, 1].long(),
                    args.assign_iou,
                )
                failure["missed_gt_full"] += int(frame["gt"].shape[0] - len(full_matched_gt))
                failure["proposal_recall_insufficient"] += int(frame["gt"].shape[0] - len(full_matched_gt))

                if "yolo_lidar_visibility" in variant_outputs and "yolo_lidar_visibility_temporal" in variant_outputs:
                    _, static_matches, static_gt = match_predictions(
                        variant_outputs["yolo_lidar_visibility"]["boxes"][:, 2:6],
                        variant_outputs["yolo_lidar_visibility"]["scores"],
                        variant_outputs["yolo_lidar_visibility"]["boxes"][:, 1].long(),
                        frame["gt"][:, 2:6],
                        frame["gt"][:, 1].long(),
                        args.assign_iou,
                    )
                    failure["temporal_drift"] += int(len(static_gt - full_matched_gt))

                if full_output.get("visibility_logits") is not None and full_output["visibility_logits"].numel() > 0:
                    pred_vis = full_output["visibility_logits"].argmax(dim=1)
                    for pred_idx, gt_idx in full_matches.items():
                        if gt_idx < gt_vis.shape[0] and gt_vis[gt_idx] > 0:
                            failure["visibility_misclassified"] += int(pred_vis[pred_idx].item() != int(gt_vis[gt_idx].item()))

                if "lidar_stats" in full_output and full_output["lidar_stats"].numel() > 0 and frame["gt"].numel() > 0:
                    full_iou = box_iou_xyxy(full_output["boxes"][:, 2:6], frame["gt"][:, 2:6])
                    for gt_idx in range(frame["gt"].shape[0]):
                        if gt_idx in full_matched_gt or full_output["boxes"].shape[0] == 0:
                            continue
                        best_pred = int(full_iou[:, gt_idx].argmax().item()) if full_iou.shape[0] > 0 else -1
                        if best_pred >= 0 and float(full_output["lidar_stats"][best_pred, 0].item()) < 3.0:
                            failure["lidar_too_sparse"] += 1

        processed_pairs += batch["img0"].shape[0]
        if 0 < args.max_pairs <= processed_pairs:
            break

    out = {
        "split": args.split,
        "ckpt": args.ckpt or None,
        "hook": hook_path,
        "imgsz": imgsz,
        "proposal_source": proposal_source,
        "dataset_root": str(ds_root),
        "protocol": {
            "main_eval_uses_gt_boxes": proposal_source == "gt",
            "gt_box_eval_is_auxiliary_only": proposal_source == "gt",
            "unique_frames_only": True,
            "visibility_bucket_enabled": True,
            "history_len": history_len,
            "permanence": permanence_cfg,
        },
        "frames_evaluated": len(seen_keys),
        "variants": {},
        "failure_analysis": failure,
    }

    for variant in variant_names:
        out["variants"][variant] = {
            "proposal_metrics": metrics[variant].summary(),
            "visibility_buckets": {bucket: bucket_metrics[variant][bucket].summary() for bucket in sorted(bucket_metrics[variant])},
        }
        note = VARIANT_SPECS[variant].get("note")
        if note:
            out["variants"][variant]["note"] = note

    out_path = resolve_path(args.out_json, root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.frames_json:
        frames_path = resolve_path(args.frames_json, root)
        frames_path.parent.mkdir(parents=True, exist_ok=True)
        frames_payload = {
            "split": args.split,
            "dataset_root": str(ds_root),
            "proposal_source": proposal_source,
            "assign_iou": args.assign_iou,
            "imgsz": imgsz,
            "coordinate_space": "original",
            "frames": frame_records,
        }
        frames_path.write_text(json.dumps(frames_payload, indent=2), encoding="utf-8")
    hook.close()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
