# scripts/train_multimodal.py
from types import SimpleNamespace
import argparse
import os
import sys
from pathlib import Path
import yaml

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb
from ultralytics import YOLO

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.data.pair_dataset import PairSequenceDataset, collate_pair
from pcor.hooks import FeatureHook, find_module_by_path
from pcor.multimodal_head import ProposalMultimodalHead, visibility_tokens_to_prior
from pcor.lidar_utils import LIDAR_FEATURE_DIM, extract_proposal_lidar_stats_from_projected
from pcor.paths import repo_root, resolve_path
from pcor.proposals import (
    ProposalSet,
    apply_box_deltas,
    assign_proposals_to_gt,
    box_iou_xyxy,
    encode_box_deltas,
    gt_to_proposals,
    limit_proposals_per_image,
    packed_to_vector,
    results_to_proposals,
)
from pcor.runtime import resolve_device
from pcor.losses import proposal_ranking_loss
from pcor.visibility_utils import visibility_weight_lookup, weighted_loss_mean

# 移动张量到device
def to_device(x, device):
    if x is None:
        return None
    return x.to(device)

#将各种不确定格式的输入（字典、列表、数字等）统一转化为一个形状为 (0,) 的标量 Tensor。
def to_scalar_loss(x: torch.Tensor | float | int | dict | list | tuple, device: torch.device) -> torch.Tensor:
    if isinstance(x, dict):
        if "loss" in x:
            x = x["loss"]  # 如果字典里有 "loss" 键，直接取它的值
        else:
            # 否则，提取字典中所有属于张量的值
            vals = [v for v in x.values() if torch.is_tensor(v)]
            # 如果有tensor，求和作为 loss；如果没有，给个 0.0
            x = sum(vals) if vals else 0.0
    if isinstance(x, (list, tuple)):
        # 如果是列表或元组，简单粗暴地取第一个元素；如果为空则给 0.0
        x = x[0] if len(x) > 0 else 0.0
    if not torch.is_tensor(x):
        # 如果此时 x 还不是 Tensor（比如是 float 或 int），则创建一个新的 Tensor
        # 并直接放置在指定的 device 上
        x = torch.tensor(float(x), device=device)
    if x.numel() == 0:
        # 如果张量是空的（元素个数为0），返回一个值为 0.0 的标量张量
        # x.new_tensor 会继承原张量的设备属性和数据类型
        return x.new_tensor(0.0)
    if x.dim() != 0:
        # 如果张量不是标量（即维度大于0，例如 [10] 或 [1, 5]）
        # 通过求平均值 mean() 将其压缩成一个单值的标量
        x = x.mean()
    return x

#从给定的元数据（检测框坐标）中计算并提取中心点的像素坐标。
def _centers_from_meta(meta: torch.Tensor) -> torch.Tensor:
    if meta.numel() == 0:
        return meta.new_zeros((0, 2))
    #通过张量切片提取边界框的四个关键坐标：
    x1, y1, x2, y2 = meta[:, 2], meta[:, 3], meta[:, 4], meta[:, 5]
    #计算中心点并堆叠
    return torch.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dim=1)

#标准化 YOLO 检测头的输出格式。把 YOLO 可能输出的原始数据统一清洗为包含 boxes、scores 和 feats 的标准字典，以便后续计算损失函数。
def _extract_det_preds(preds):
    """Normalize Detect head outputs to a dict with 'boxes', 'scores', 'feats'."""
    if isinstance(preds, (tuple, list)) and len(preds) == 2 and isinstance(preds[1], dict):
        preds = preds[1]
    if isinstance(preds, dict) and "one2many" in preds:
        preds = preds["one2many"]
    if not isinstance(preds, dict):
        raise RuntimeError("Unsupported YOLO output format for paper-style det loss.")
    if not all(k in preds for k in ("boxes", "scores", "feats")):
        raise RuntimeError("YOLO preds missing boxes/scores/feats needed for paper det loss.")
    return preds

def _xywh_to_xyxy(xywh: torch.Tensor) -> torch.Tensor:
    """xywh: [...,4] -> xyxy"""
    x, y, w, h = xywh.unbind(-1)
    x1 = x - w / 2.0
    y1 = y - h / 2.0
    x2 = x + w / 2.0
    y2 = y + h / 2.0
    return torch.stack([x1, y1, x2, y2], dim=-1)


def _box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a:[M,4], b:[N,4] -> IoU [M,N]"""
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.shape[0], b.shape[0]))
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = torch.maximum(ax1, bx1)
    iy1 = torch.maximum(ay1, by1)
    ix2 = torch.minimum(ax2, bx2)
    iy2 = torch.minimum(ay2, by2)
    iw = torch.clamp(ix2 - ix1, min=0)
    ih = torch.clamp(iy2 - iy1, min=0)
    inter = iw * ih
    area_a = torch.clamp(ax2 - ax1, min=0) * torch.clamp(ay2 - ay1, min=0)
    area_b = torch.clamp(bx2 - bx1, min=0) * torch.clamp(by2 - by1, min=0)
    union = area_a + area_b - inter + 1e-9
    return inter / union


def paper_det_loss(preds, gt: torch.Tensor, det_module) -> torch.Tensor:
    """
    Paper-aligned detection loss: Ldet = L1(bbox) + CE(cls).
    We decode YOLO head outputs, then match each GT to its best-IoU prediction.
    """
    if gt.numel() == 0:
        return gt.new_tensor(0.0)

    pred_dict = _extract_det_preds(preds)
    # Decode to xywh (B,4,N) -> (B,N,4) -> xyxy
    dbox = det_module._get_decode_boxes(pred_dict)  # [B,4,N] in pixels
    dbox = dbox.permute(0, 2, 1).contiguous()  # [B,N,4]
    dbox_xyxy = _xywh_to_xyxy(dbox)
    scores = pred_dict["scores"]  # [B, nc, N] (logits)

    total = 0.0
    count = 0
    B = int(scores.shape[0])
    for b in range(B):
        gt_b = gt[gt[:, 0] == b]
        if gt_b.numel() == 0:
            continue
        gt_boxes = gt_b[:, 2:6]
        gt_cls = gt_b[:, 1].long()
        pred_boxes = dbox_xyxy[b]

        iou = _box_iou_xyxy(gt_boxes, pred_boxes)  # [M,N]
        best = iou.argmax(dim=1)

        matched_boxes = pred_boxes[best]
        l1 = F.l1_loss(matched_boxes, gt_boxes, reduction="mean")

        logits = scores[b][:, best].transpose(0, 1).contiguous()  # [M, nc]
        cls = F.cross_entropy(logits, gt_cls, reduction="mean")

        total = total + (l1 + cls)
        count += 1

    return total / max(1, count)


def build_det_batch_ultralytics(img: torch.Tensor, gt_xyxy: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Build the minimal Ultralytics detection-loss batch from xyxy GT boxes.
    """
    device = img.device
    _, _, h, w = img.shape
    if gt_xyxy is None or gt_xyxy.numel() == 0:
        return {
            "img": img,
            "batch_idx": torch.zeros((0,), dtype=torch.long, device=device),
            "cls": torch.zeros((0, 1), dtype=torch.float32, device=device),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
        }

    batch_idx = gt_xyxy[:, 0].long()
    cls = gt_xyxy[:, 1:2].float()
    boxes = gt_xyxy[:, 2:6].float()
    x1, y1, x2, y2 = boxes.unbind(dim=1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = (x2 - x1).clamp(min=1.0)
    bh = (y2 - y1).clamp(min=1.0)
    bboxes = torch.stack([cx / w, cy / h, bw / w, bh / h], dim=1)
    return {"img": img, "batch_idx": batch_idx, "cls": cls, "bboxes": bboxes}


def ultralytics_det_loss(model, preds, img: torch.Tensor, gt_xyxy: torch.Tensor) -> torch.Tensor:
    """Use the detector's native loss instead of the paper-style best-IoU proxy."""
    force_loss_hyp_gains(model)
    batch = build_det_batch_ultralytics(img, gt_xyxy)
    det_loss, _ = model.loss(batch, preds=preds)
    return to_scalar_loss(det_loss, img.device)


def gather_lidar_stats(
    proposals: ProposalSet,
    batch_meta: list[dict | None],
    batch_lidar: list[torch.Tensor | None],
    batch_lidar_uv: list[torch.Tensor | None],
    device: torch.device,
) -> torch.Tensor:
    if len(proposals) == 0:
        return torch.zeros((0, LIDAR_FEATURE_DIM), dtype=torch.float32, device=device)

    rows = []
    for bi in range(len(batch_meta)):
        idx = torch.where(proposals.boxes[:, 0].long() == bi)[0]
        if idx.numel() == 0:
            continue
        meta = batch_meta[bi] if bi < len(batch_meta) else None
        points = batch_lidar[bi] if bi < len(batch_lidar) else None
        uv = batch_lidar_uv[bi] if bi < len(batch_lidar_uv) else None
        stats = extract_proposal_lidar_stats_from_projected(
            proposals.boxes[idx, 2:6],
            frame_meta=meta,
            points_cam=points.to(device) if points is not None else None,
            uv=uv.to(device) if uv is not None else None,
        )
        rows.append((idx, stats.to(device)))

    out = torch.zeros((len(proposals), LIDAR_FEATURE_DIM), dtype=torch.float32, device=device)
    for idx, stats in rows:
        out[idx] = stats
    return out


def visibility_targets_from_assignment(vis: torch.Tensor | None, matched: torch.Tensor) -> torch.Tensor | None:
    if vis is None or vis.numel() == 0:
        return None
    targets = torch.zeros_like(vis, dtype=torch.long)
    known = matched & (vis > 0)
    targets[known] = vis[known].long().clamp(min=1, max=4)
    return targets


def build_proposal_history_pairs(
    meta0: torch.Tensor,
    meta1: torch.Tensor,
    assign0: dict[str, torch.Tensor],
    assign1: dict[str, torch.Tensor],
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    if meta0.numel() == 0 or meta1.numel() == 0:
        return pairs

    ids0 = assign0["ids"]
    ids1 = assign1["ids"]
    if ids0.numel() == 0 or ids1.numel() == 0:
        return pairs

    for i1 in range(meta1.shape[0]):
        tid = int(ids1[i1].item())
        if tid < 0:
            continue
        cls = int(meta1[i1, 1].item())
        cand = torch.where((ids0 == tid) & (meta0[:, 1].long() == cls))[0]
        if cand.numel() == 0:
            continue
        if cand.numel() == 1:
            pairs.append((int(cand.item()), i1))
            continue
        iou = box_iou_xyxy(meta1[i1 : i1 + 1, 2:6], meta0[cand, 2:6]).view(-1)
        pairs.append((int(cand[iou.argmax()].item()), i1))
    return pairs


def build_history_bank(
    prev_features: torch.Tensor,
    next_count: int,
    pairs: list[tuple[int, int]],
    history_len: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if prev_features.numel() == 0 or next_count <= 0 or len(pairs) == 0 or history_len <= 0:
        return None, None
    history = prev_features.new_zeros((next_count, history_len, prev_features.shape[1]))
    history_mask = torch.zeros((next_count, history_len), dtype=torch.bool, device=prev_features.device)
    for i0, i1 in pairs:
        if 0 <= i0 < prev_features.shape[0] and 0 <= i1 < next_count:
            history[i1, 0] = prev_features[i0]
            history_mask[i1, 0] = True
    return history, history_mask


def build_permanence_targets(
    proposals0: ProposalSet,
    assign0: dict[str, torch.Tensor],
    proposals1: ProposalSet,
    assign1: dict[str, torch.Tensor],
    gt1: torch.Tensor,
    gt_ids1: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = proposals0.device
    survival = torch.zeros((len(proposals0),), dtype=torch.float32, device=device)
    next_gt = torch.full((len(proposals0),), -1, dtype=torch.long, device=device)
    reappear = torch.zeros((len(proposals0),), dtype=torch.bool, device=device)
    if len(proposals0) == 0 or gt1.numel() == 0 or gt_ids1 is None or gt_ids1.numel() == 0:
        return survival, next_gt, reappear

    matched1_ids = set()
    matched1 = assign1["gt_index"] >= 0
    for idx in torch.where(matched1 & (assign1["ids"] >= 0))[0].tolist():
        key = (
            int(proposals1.boxes[idx, 0].item()),
            int(proposals1.boxes[idx, 1].item()),
            int(assign1["ids"][idx].item()),
        )
        matched1_ids.add(key)

    for idx in torch.where((assign0["gt_index"] >= 0) & (assign0["ids"] >= 0))[0].tolist():
        tid = int(assign0["ids"][idx].item())
        batch_id = int(proposals0.boxes[idx, 0].item())
        cls = int(proposals0.boxes[idx, 1].item())
        candidates = torch.where(
            (gt1[:, 0].long() == batch_id)
            & (gt1[:, 1].long() == cls)
            & (gt_ids1.to(device).long() == tid)
        )[0]
        if candidates.numel() == 0:
            continue
        survival[idx] = 1.0
        if candidates.numel() == 1:
            best = candidates[0]
        else:
            centers_prop = _centers_from_meta(proposals0.boxes[idx : idx + 1])
            centers_gt = _centers_from_meta(gt1[candidates])
            best = candidates[torch.cdist(centers_prop, centers_gt, p=2.0).view(-1).argmin()]
        next_gt[idx] = int(best.item())
        reappear[idx] = (batch_id, cls, tid) not in matched1_ids
    return survival, next_gt, reappear


def build_prev_centers(meta0: torch.Tensor, meta1: torch.Tensor, pairs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build prev_centers for both frames using cross-frame pairs.
    For unmatched nodes, prev_center = current center (velocity ~ 0).
    """
    c0 = _centers_from_meta(meta0)
    c1 = _centers_from_meta(meta1)
    prev0 = c0.clone()
    prev1 = c1.clone()
    for i0, i1 in pairs:
        if 0 <= i0 < c0.shape[0] and 0 <= i1 < c1.shape[0]:
            prev1[i1] = c0[i0]
            prev0[i0] = c1[i1]
    return prev0, prev1

def temporal_consistency_loss(e0: torch.Tensor, e1: torch.Tensor, pairs: list[tuple[int, int]]) -> torch.Tensor:
    """Paper-aligned temporal term: sum_i ||f_{t+1}^i - f_t^i||^2."""
    if len(pairs) == 0:
        return e0.new_tensor(0.0)
    i0 = torch.tensor([p[0] for p in pairs], device=e0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=e0.device, dtype=torch.long)
    return F.mse_loss(e0[i0], e1[i1])


def contrastive_margin_loss(
    e0: torch.Tensor,
    e1: torch.Tensor,
    pairs: list[tuple[int, int]],
    margin_pos: float,
    margin_neg: float,
) -> torch.Tensor:
    """
    Margin-based contrastive loss on cosine similarity.
    Enforce pos_sim >= margin_pos and hard_neg_sim <= margin_neg.
    """
    if len(pairs) == 0:
        return e0.new_tensor(0.0)

    i0 = torch.tensor([p[0] for p in pairs], device=e0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=e0.device, dtype=torch.long)

    q = e0[i0]
    sim = q @ e1.t()  # cosine sim if embeddings normalized

    pos = sim[torch.arange(sim.shape[0], device=sim.device), i1]
    loss_pos = F.relu(margin_pos - pos).mean()

    if e1.shape[0] <= 1:
        return loss_pos

    neg = sim.clone()
    neg[torch.arange(sim.shape[0], device=sim.device), i1] = -1.0
    hard_neg = neg.max(dim=1).values
    loss_neg = F.relu(hard_neg - margin_neg).mean()
    return loss_pos + loss_neg


def circle_loss(
    e0: torch.Tensor,
    e1: torch.Tensor,
    pairs: list[tuple[int, int]],
    margin: float = 0.25,
    gamma: float = 80.0,
) -> torch.Tensor:
    """
    Circle Loss on cosine similarity with single positive per anchor.
    Ref: "Circle Loss: A Unified Perspective of Pair Similarity Optimization"
    """
    if len(pairs) == 0:
        return e0.new_tensor(0.0)

    i0 = torch.tensor([p[0] for p in pairs], device=e0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=e0.device, dtype=torch.long)

    e0n = F.normalize(e0, dim=1)
    e1n = F.normalize(e1, dim=1)
    sim = e0n[i0] @ e1n.t()  # [P, K1]
    pos = sim[torch.arange(sim.shape[0], device=sim.device), i1]  # [P]

    if e1n.shape[0] <= 1:
        return (1.0 - pos).mean()

    neg = sim.clone()
    neg[torch.arange(sim.shape[0], device=sim.device), i1] = -1.0

    alpha_p = F.relu(1.0 + margin - pos)
    alpha_n = F.relu(neg + margin)
    delta_p = 1.0 - margin
    delta_n = margin

    logit_p = -gamma * alpha_p * (pos - delta_p)  # [P]
    logit_n = gamma * alpha_n * (neg - delta_n)   # [P, K1]
    logsumexp_n = torch.logsumexp(logit_n, dim=1)  # [P]
    return F.softplus(logit_p + logsumexp_n).mean()


def hard_triplet_loss(
    e0: torch.Tensor,
    e1: torch.Tensor,
    pairs: list[tuple[int, int]],
    margin: float = 0.2,
) -> torch.Tensor:
    """
    Hard triplet loss using hardest negative in e1 for each anchor in e0.
    Encourages pos_sim >= neg_sim + margin.
    """
    if len(pairs) == 0:
        return e0.new_tensor(0.0)

    i0 = torch.tensor([p[0] for p in pairs], device=e0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=e0.device, dtype=torch.long)

    e0n = F.normalize(e0, dim=1)
    e1n = F.normalize(e1, dim=1)
    sim = e0n[i0] @ e1n.t()  # [P, K1]
    pos = sim[torch.arange(sim.shape[0], device=sim.device), i1]

    if e1n.shape[0] <= 1:
        return F.relu(margin - pos).mean()

    neg = sim.clone()
    neg[torch.arange(sim.shape[0], device=sim.device), i1] = -1.0
    hard_neg = neg.max(dim=1).values
    return F.relu(margin + hard_neg - pos).mean()


def supcon_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Supervised contrastive loss (SupCon) with multi-positive support.
    z: [N,D] embeddings
    labels: [N] int labels, -1 treated as invalid
    """
    if z.numel() == 0 or labels.numel() == 0:
        return z.new_tensor(0.0)

    valid = labels >= 0
    if valid.sum().item() < 2:
        return z.new_tensor(0.0)

    z = F.normalize(z[valid], dim=1)
    labels = labels[valid]
    n = z.shape[0]
    if n < 2:
        return z.new_tensor(0.0)

    sim = (z @ z.t()) / max(1e-6, temperature)
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(~mask, -1e9)

    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & mask
    pos_count = pos_mask.sum(dim=1)
    if (pos_count > 0).sum().item() == 0:
        return z.new_tensor(0.0)

    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    loss = -(log_prob * pos_mask).sum(dim=1) / pos_count.clamp(min=1)
    loss = loss[pos_count > 0].mean()
    return loss


def filter_pairs_by_iou(
    meta0: torch.Tensor,
    meta1: torch.Tensor,
    pairs: list[tuple[int, int]],
    iou_thres: float,
) -> list[tuple[int, int]]:
    if len(pairs) == 0:
        return []
    i0 = torch.tensor([p[0] for p in pairs], device=meta0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=meta0.device, dtype=torch.long)
    b0 = meta0[i0, 2:6]
    b1 = meta1[i1, 2:6]
    iou_mat = _box_iou_xyxy(b0, b1)
    iou = iou_mat.diag()
    keep = iou >= iou_thres
    if keep.any():
        idx = keep.nonzero(as_tuple=False).flatten().tolist()
        return [pairs[k] for k in idx]
    return []


def select_positive_pairs(
    meta0: torch.Tensor,
    meta1: torch.Tensor,
    pairs: list[tuple[int, int]],
    ids0: torch.Tensor | None,
    ids1: torch.Tensor | None,
    cfg: dict,
) -> list[tuple[int, int]]:
    """
    ID-first positive mining with a motion-aware gate.
    Fixed IoU>=0.5 is no longer the only criterion.
    """
    if len(pairs) == 0:
        return []

    fallback_iou = float(cfg.get("fallback_iou", 0.1))
    id_center_radius = float(cfg.get("id_center_radius", 4.0))
    fallback_center_radius = float(cfg.get("fallback_center_radius", 1.5))
    id_min_iou = float(cfg.get("id_min_iou", 0.0))

    kept: list[tuple[int, int]] = []
    for i0, i1 in pairs:
        if not (0 <= i0 < meta0.shape[0] and 0 <= i1 < meta1.shape[0]):
            continue

        box0 = meta0[i0, 2:6].unsqueeze(0)
        box1 = meta1[i1, 2:6].unsqueeze(0)
        iou = float(_box_iou_xyxy(box0, box1)[0, 0].item())

        c0 = _centers_from_meta(meta0[i0 : i0 + 1])[0]
        c1 = _centers_from_meta(meta1[i1 : i1 + 1])[0]
        center_gap = float(torch.norm(c0 - c1, p=2).item())

        w0 = float((box0[0, 2] - box0[0, 0]).clamp(min=1.0).item())
        h0 = float((box0[0, 3] - box0[0, 1]).clamp(min=1.0).item())
        w1 = float((box1[0, 2] - box1[0, 0]).clamp(min=1.0).item())
        h1 = float((box1[0, 3] - box1[0, 1]).clamp(min=1.0).item())
        diag_ref = max((w0 * w0 + h0 * h0) ** 0.5, (w1 * w1 + h1 * h1) ** 0.5, 1.0)

        same_id = False
        if ids0 is not None and ids1 is not None:
            id0 = int(ids0[i0].item())
            id1 = int(ids1[i1].item())
            same_id = id0 >= 0 and id0 == id1

        if same_id:
            if center_gap <= id_center_radius * diag_ref or iou >= id_min_iou:
                kept.append((i0, i1))
            continue

        if iou >= fallback_iou and center_gap <= fallback_center_radius * diag_ref:
            kept.append((i0, i1))

    return kept


def positive_pair_loss(
    e0: torch.Tensor,
    e1: torch.Tensor,
    pairs: list[tuple[int, int]],
    mode: str = "huber",
    delta: float = 1.0,
) -> torch.Tensor:
    if len(pairs) == 0:
        return e0.new_tensor(0.0)
    i0 = torch.tensor([p[0] for p in pairs], device=e0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=e0.device, dtype=torch.long)
    if mode == "mse":
        return F.mse_loss(e0[i0], e1[i1])
    return F.smooth_l1_loss(e0[i0], e1[i1], beta=delta)


def emb_norm_loss(e: torch.Tensor, target: float = 1.0) -> torch.Tensor:
    """Encourage embedding norms to stay near target (helps stability)."""
    if e.numel() == 0:
        return e.new_tensor(0.0)
    return ((e.norm(dim=1) - target) ** 2).mean()


def vicreg_var_loss(x: torch.Tensor, target: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """
    VICReg variance term: penalize collapsed dimensions by enforcing std >= target.
    """
    if x.numel() == 0 or x.shape[0] < 2:
        return x.new_tensor(0.0)
    std = torch.sqrt(x.var(dim=0) + eps)
    return F.relu(target - std).mean()


def vicreg_cov_loss(x: torch.Tensor) -> torch.Tensor:
    """
    VICReg covariance term: decorrelate embedding dimensions.
    """
    if x.numel() == 0 or x.shape[0] < 2:
        return x.new_tensor(0.0)
    x = x - x.mean(dim=0)
    cov = (x.T @ x) / (x.shape[0] - 1)
    off_diag = cov.flatten()[:-1].view(cov.size(0) - 1, cov.size(1) + 1)[:, 1:]
    return (off_diag ** 2).mean()


def apply_roi_crop_batch(
    imgs: torch.Tensor,
    gt: torch.Tensor,
    pad_ratio: float,
    min_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Paper-aligned ROI focusing: crop around GT boxes, resize back to imgsz.
    imgs: [B,3,H,W], gt: [K,6] (b,cls,x1,y1,x2,y2).
    """
    if gt.numel() == 0:
        return imgs, gt

    B, _, H, W = imgs.shape
    new_imgs = imgs.clone()
    new_gt_rows = []

    for b in range(B):
        gt_b = gt[gt[:, 0] == b]
        if gt_b.numel() == 0:
            continue

        x1 = gt_b[:, 2].min().item()
        y1 = gt_b[:, 3].min().item()
        x2 = gt_b[:, 4].max().item()
        y2 = gt_b[:, 5].max().item()

        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_w = bw * pad_ratio
        pad_h = bh * pad_ratio
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        rw = max(bw + 2 * pad_w, float(min_size))
        rh = max(bh + 2 * pad_h, float(min_size))

        rx1 = max(0.0, cx - rw / 2.0)
        ry1 = max(0.0, cy - rh / 2.0)
        rx2 = min(float(W), cx + rw / 2.0)
        ry2 = min(float(H), cy + rh / 2.0)

        # make sure bounds are valid
        if rx2 <= rx1 + 1 or ry2 <= ry1 + 1:
            new_gt_rows.append(gt_b)
            continue

        ix1, iy1 = int(rx1), int(ry1)
        ix2, iy2 = int(rx2), int(ry2)

        crop = imgs[b : b + 1, :, iy1:iy2, ix1:ix2]
        crop_h = max(1, iy2 - iy1)
        crop_w = max(1, ix2 - ix1)
        scale_x = W / float(crop_w)
        scale_y = H / float(crop_h)

        resized = F.interpolate(crop, size=(H, W), mode="bilinear", align_corners=False)
        new_imgs[b] = resized[0]

        # adjust GT into cropped-resized coords
        gt_adj = gt_b.clone()
        gt_adj[:, 2] = (gt_adj[:, 2] - ix1) * scale_x
        gt_adj[:, 3] = (gt_adj[:, 3] - iy1) * scale_y
        gt_adj[:, 4] = (gt_adj[:, 4] - ix1) * scale_x
        gt_adj[:, 5] = (gt_adj[:, 5] - iy1) * scale_y

        gt_adj[:, 2:6] = gt_adj[:, 2:6].clamp(min=0.0, max=float(W - 1))
        new_gt_rows.append(gt_adj)

    if not new_gt_rows:
        return imgs, gt
    new_gt = torch.cat(new_gt_rows, dim=0)
    return new_imgs, new_gt


def safe_build_pairs(meta0, meta1, iou_th: float, ids0=None, ids1=None, ids_only: bool = False):
    """
    Call build_pseudo_matches in a version-tolerant way.
    Prefer IDs if the function supports it.
    """
    # Try: (meta0, meta1, iou_th, ids0=?, ids1=?, ids_only=?)
    try:
        return build_pseudo_matches(meta0, meta1, iou_th, ids0=ids0, ids1=ids1, ids_only=ids_only)
    except TypeError:
        pass
    # Try: (meta0, meta1, iou_th)
    try:
        return build_pseudo_matches(meta0, meta1, iou_th)
    except TypeError:
        pass
    # Try: (meta0, meta1)
    return build_pseudo_matches(meta0, meta1)


def force_loss_hyp_gains(model, box=7.5, cls=0.5, dfl=1.5):
    """
    目标：确保 Ultralytics loss 内部 self.hyp.box/cls/dfl 一定存在。
    适配 hyp 为 dict / SimpleNamespace / 任意对象。
    """
    if not hasattr(model, "criterion") or model.criterion is None:
        if hasattr(model, "init_criterion"):
            model.criterion = model.init_criterion()
        if model.criterion is None:
            return

    hyp = getattr(model.criterion, "hyp", None)

    # hyp 为空：直接建
    if hyp is None:
        model.criterion.hyp = SimpleNamespace(box=box, cls=cls, dfl=dfl)
    elif isinstance(hyp, dict):
        # dict：补齐再转 namespace
        hyp.setdefault("box", box)
        hyp.setdefault("cls", cls)
        hyp.setdefault("dfl", dfl)
        model.criterion.hyp = SimpleNamespace(**hyp)
    else:
        # namespace / 其他对象：缺啥补啥（这是你现在最需要的）
        if not hasattr(hyp, "box"):
            setattr(hyp, "box", box)
        if not hasattr(hyp, "cls"):
            setattr(hyp, "cls", cls)
        if not hasattr(hyp, "dfl"):
            setattr(hyp, "dfl", dfl)

    # Some builds expose model.args as dict while downstream expects attr-access.
    if hasattr(model, "args") and isinstance(model.args, dict):
        model.args = SimpleNamespace(**model.args)


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint_cfg", default="configs/joint.yaml")
    ap.add_argument("--dataset_cfg", default="configs/pair_dataset.yaml")
    #pair_dataset is the main yaml for this, the nuscenes.yaml is vice yaml for this
    ap.add_argument("--yolo_weights", default="yolo12n.pt")
    ap.add_argument("--yolo_data", default="configs/yolo_dataset.yaml", help="YOLO data yaml (for nc sanity check)")
    ap.add_argument("--device", default=None, help="override cfg['device']")
    ap.add_argument("--resume", default="", help="optional checkpoint path")
    ap.add_argument("--reset_yolo_head", action="store_true", help="reset YOLO detect head if nc mismatches data")
    ap.add_argument("--runs_dir", default="", help="checkpoint output dir; defaults to cfg['runs_dir'] or runs_multimodal")
    args = ap.parse_args()

    root = repo_root()

    cfg_path = resolve_path(args.joint_cfg, root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    dcfg_path = resolve_path(args.dataset_cfg, root)
    if not dcfg_path.exists():
        # fallback for older name
        dcfg_path = resolve_path("configs/nuscenes.yaml", root)
    dcfg = yaml.safe_load(dcfg_path.read_text(encoding="utf-8"))

    device_str = resolve_device(args.device or cfg.get("device", "cpu"))
    device = torch.device(device_str)

    imgsz = int(cfg.get("imgsz", 640))
    batch_size = int(cfg.get("batch", 4))
    epochs = int(cfg.get("epochs", 50))

    det_loss_mode = str(cfg.get("det_loss_mode", "yolo_native")).strip().lower()
    if det_loss_mode not in {"yolo_native", "paper_ablation"}:
        raise RuntimeError(f"Unsupported det_loss_mode={det_loss_mode!r}")

    lam_det = float(cfg.get("lambda_det", 0.0))
    lam_trk = float(cfg.get("lambda_track", 0.2))
    track_temporal_lambda = float(cfg.get("track_temporal_lambda", 0.1))
    contrastive_lambda = float(cfg.get("contrastive_lambda", 0.2))
    contrastive_temperature = float(cfg.get("contrastive_temperature", 0.07))
    contrastive_margin_pos = float(cfg.get("contrastive_margin_pos", 0.9))
    contrastive_margin_neg = float(cfg.get("contrastive_margin_neg", 0.7))
    circle_lambda = float(cfg.get("circle_lambda", 0.0))
    circle_margin = float(cfg.get("circle_margin", 0.25))
    circle_gamma = float(cfg.get("circle_gamma", 80.0))
    hard_triplet_lambda = float(cfg.get("hard_triplet_lambda", 0.0))
    hard_triplet_margin = float(cfg.get("hard_triplet_margin", 0.2))
    supcon_lambda = float(cfg.get("supcon_lambda", 0.0))
    supcon_temperature = float(cfg.get("supcon_temperature", contrastive_temperature))
    supcon_iou_thres = float(cfg.get("supcon_iou_thres", 0.5))
    pos_mse_lambda = float(cfg.get("pos_mse_lambda", 0.0))
    pos_huber_lambda = float(cfg.get("pos_huber_lambda", 0.0))
    pos_huber_delta = float(cfg.get("pos_huber_delta", 1.0))
    id_cls_lambda = float(cfg.get("id_classification", {}).get("lambda", 0.0))
    emb_norm_lambda = float(cfg.get("emb_norm_lambda", 0.01))
    emb_norm_target = float(cfg.get("emb_norm_target", 1.0))
    vicreg_var_lambda = float(cfg.get("vicreg_var_lambda", 0.0))
    vicreg_cov_lambda = float(cfg.get("vicreg_cov_lambda", 0.0))
    vicreg_std_target = float(cfg.get("vicreg_std_target", 1.0))
    vicreg_eps = float(cfg.get("vicreg_eps", 1e-4))
    iou_th = float(cfg.get("match_iou_thres", 0.5))
    temp = float(cfg.get("temperature", 0.07))
    roi_out = int(cfg.get("roi_align", {}).get("out_size", 7))
    ids_only = bool(cfg.get("use_ids_only", False))
    positive_cfg = dict(cfg.get("positive_mining", {}) or {})
    positive_cfg.setdefault("fallback_iou", supcon_iou_thres)
    proposal_cfg = dict(cfg.get("proposal_training", {}) or {})
    proposal_source = str(proposal_cfg.get("proposal_source", "detector")).strip().lower()
    if proposal_source not in {"detector", "gt"}:
        raise RuntimeError(f"Unsupported proposal_source={proposal_source!r}")
    proposal_conf = float(proposal_cfg.get("det_conf", 0.25))
    proposal_iou = float(proposal_cfg.get("det_iou", 0.7))
    proposal_head_conf = float(proposal_cfg.get("head_det_conf", proposal_conf))
    proposal_head_iou = float(proposal_cfg.get("head_det_iou", proposal_iou))
    proposal_head_max_per_image = int(proposal_cfg.get("head_max_per_image", 0))
    proposal_assign_iou = float(proposal_cfg.get("assign_iou", 0.5))
    proposal_score_lambda = float(proposal_cfg.get("score_lambda", 1.0))
    proposal_box_lambda = float(proposal_cfg.get("box_lambda", 1.0))
    proposal_visibility_lambda = float(proposal_cfg.get("visibility_lambda", 0.5))
    proposal_ranking_lambda = float(proposal_cfg.get("ranking_lambda", 0.0))
    proposal_ranking_margin = float(proposal_cfg.get("ranking_margin", 0.0))
    proposal_ranking_max_pairs = int(proposal_cfg.get("ranking_max_pairs_per_group", 256))
    proposal_ranking_use_detector_score = bool(proposal_cfg.get("ranking_use_detector_score", True))
    proposal_gate_target_lambda = float(proposal_cfg.get("gate_target_lambda", 0.0))
    proposal_visibility_ignore_unknown = bool(proposal_cfg.get("visibility_ignore_unknown", False))
    proposal_visibility_loss_weights = proposal_cfg.get("visibility_loss_weights")
    proposal_gate_target_weights = proposal_cfg.get("gate_target_weights")
    temporal_memory_cfg = dict(cfg.get("temporal_memory", {}) or {})
    temporal_history = max(1, int(temporal_memory_cfg.get("length", 1)))
    permanence_cfg = dict(cfg.get("permanence", {}) or {})
    permanence_enabled = bool(permanence_cfg.get("enabled", False))
    permanence_survival_lambda = float(permanence_cfg.get("survival_lambda", 0.0))
    permanence_reappearance_lambda = float(permanence_cfg.get("reappearance_lambda", 0.0))
    permanence_next_box_lambda = float(permanence_cfg.get("next_box_lambda", 0.0))
    permanence_pos_weight = float(permanence_cfg.get("survival_pos_weight", 2.0))

    roi_cfg = cfg.get("roi_crop", {}) or {}
    roi_enabled = bool(roi_cfg.get("enabled", False))
    roi_pad_ratio = float(roi_cfg.get("pad_ratio", 0.1))
    roi_min_size = int(roi_cfg.get("min_size", 64))
    if roi_enabled:
        print("[WARN] GT-driven roi_crop is enabled; treat this as ablation only, not the main protocol.")

    freeze_yolo = bool(cfg.get("freeze_yolo", False))
    two_stage_epochs = int(cfg.get("two_stage_epochs", 0))
    if freeze_yolo:
        two_stage_epochs = 0

    # ---------------- Dataset ----------------
    base_root = resolve_path(dcfg["root"], root) if dcfg.get("root") else None

    def _resolve_dataset_root(p: str | None) -> Path | None:
        if not p:
            return None
        # If p is absolute, resolve_path keeps it; otherwise resolve relative to base_root
        return resolve_path(p, base_root or root)

    train_root = _resolve_dataset_root(dcfg.get("train_root")) or base_root
    if train_root is None:
        raise RuntimeError("dataset config must set root or train_root")
    member_index_db = dcfg.get("member_index_db")

    if ids_only and not dcfg.get("ids_subdir"):
        raise RuntimeError("use_ids_only=true but dataset_cfg has no ids_subdir.")

    ds = PairSequenceDataset(
        root=str(train_root),
        images_subdir=dcfg.get("images_subdir", "images"),
        labels_subdir=dcfg.get("labels_subdir", "labels"),
        ids_subdir=dcfg.get("ids_subdir", None),  # if you made ids/
        visibility_subdir=dcfg.get("visibility_subdir"),
        meta_subdir=dcfg.get("meta_subdir"),
        sensor_root=dcfg.get("sensor_root", None) or None,
        member_index_db=str(resolve_path(member_index_db, root)) if member_index_db else None,
        load_lidar=bool(dcfg.get("load_lidar", False)),
        lidar_num_sweeps=int(dcfg.get("lidar_num_sweeps", 1)),
        imgsz=imgsz,
        img_exts=dcfg.get("img_exts", [".jpg", ".png", ".jpeg"]),
    )
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 4)),
        collate_fn=collate_pair,
        pin_memory=False,
    )

    # ---------------- YOLO ----------------
    yolo_weights = resolve_path(args.yolo_weights, root)
    yolo = YOLO(str(yolo_weights))
    model = yolo.model.to(device)

    # Optional sanity check: ensure model nc matches dataset classes
    yolo_data_path = resolve_path(args.yolo_data, root)
    data_nc = None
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

    # try to read model nc
    model_nc = None
    det_module = None
    for m in model.modules():
        if getattr(m, "__class__", None) and m.__class__.__name__.lower() == "detect" and hasattr(m, "nc"):
            model_nc = int(m.nc)
            det_module = m
            break

    if data_nc is not None and model_nc is not None and data_nc != model_nc:
        print(
            f"[WARN] YOLO head nc={model_nc} but dataset has {data_nc} classes. "
            "Detection loss may stagnate."
        )
        if args.reset_yolo_head or bool(cfg.get("reset_yolo_head", False)):
            try:
                from ultralytics.nn.modules.head import Detect

                ch = tuple(m[0].conv.in_channels for m in det_module.cv2)
                new_det = Detect(
                    nc=data_nc,
                    reg_max=det_module.reg_max,
                    end2end=getattr(det_module, "end2end", False),
                    ch=ch,
                )
                # keep regression branch weights (class-agnostic)
                new_det.cv2.load_state_dict(det_module.cv2.state_dict(), strict=False)
                if hasattr(det_module, "dfl"):
                    try:
                        new_det.dfl.load_state_dict(det_module.dfl.state_dict(), strict=False)
                    except Exception:
                        pass
                if hasattr(det_module, "stride"):
                    new_det.stride = det_module.stride
                if hasattr(model, "model") and len(model.model) > 0:
                    model.model[-1] = new_det.to(device)
                    det_module = new_det
                    model_nc = data_nc
                model.nc = data_nc
                print(f"[INFO] Reset YOLO detect head to nc={data_nc}")
            except Exception as e:
                print(f"[WARN] Failed to reset YOLO head: {e}")

    # init criterion if available (ultralytics versions differ)
    if hasattr(model, "init_criterion"):
        model.criterion = model.init_criterion()

    if det_module is None:
        raise RuntimeError("Detect module not found in YOLO model; cannot run paper-aligned det loss.")
    # 关键：初始化后立刻兜底补 hyp / args
    force_loss_hyp_gains(model)
    if det_loss_mode == "paper_ablation":
        print("[WARN] Using paper_det_loss as an ablation. The main protocol should use det_loss_mode=yolo_native.")

    def _set_requires_grad(mod: torch.nn.Module, flag: bool) -> None:
        for p in mod.parameters():
            p.requires_grad = flag

    # Freeze if requested (or during stage1 of two-stage training)
    if freeze_yolo or two_stage_epochs > 0:
        _set_requires_grad(model, False)
        model.eval()  # avoid BN updates while frozen
    else:
        # Ultralytics loads models with requires_grad=False by default (inference)
        _set_requires_grad(model, True)
        model.train()

    # ---------------- Feature Hook ----------------
    hook_path = cfg.get("feature_hook", {}).get("module_path", "model.15")
    hook_module = find_module_by_path(model, hook_path)
    feat_hook = FeatureHook(hook_module)

    # sanity: make sure hook fires
    with torch.no_grad():
        _ = model(torch.zeros(1, 3, imgsz, imgsz, device=device))
    if feat_hook.feat is None:
        raise RuntimeError(
            f"Backbone feature hook did not capture features at '{hook_path}'. "
            f"Try another hook (model.14/15/17/18/20)."
        )
    print(f"[HOOK] path={hook_path} feat_shape={tuple(feat_hook.feat.shape)}")

    # ---------------- Multimodal Head ----------------
    proposal_head = ProposalMultimodalHead(cfg).to(device)
    proposal_head.train()

    # ---------------- Optimizer ----------------
    finetune_yolo_with_track = bool(cfg.get("finetune_yolo_with_track", False))

    lr_default = float(cfg.get("lr", 1e-4))
    lr_head = float(cfg.get("lr_head", lr_default))
    lr_det = float(cfg.get("lr_det", lr_default))

    params = [{"params": proposal_head.parameters(), "lr": lr_head}]
    if (lam_det > 0.0 or finetune_yolo_with_track or two_stage_epochs > 0) and (not freeze_yolo):
        params.append({"params": model.parameters(), "lr": lr_det})

    opt = torch.optim.AdamW(
        params,
        lr=lr_det,
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )

    # ---------------- Resume ----------------
    if args.resume:
        resume_path = resolve_path(args.resume, root)
        ckpt = torch.load(str(resume_path), map_location="cpu")
        if isinstance(ckpt, dict):
            if "yolo" in ckpt:
                model.load_state_dict(ckpt["yolo"], strict=False)
            for key in ("proposal_head", "multimodal_head", "head", "pcor"):
                if key in ckpt:
                    proposal_head.load_state_dict(ckpt[key], strict=False)
                    break
        print(f"[RESUME] loaded {resume_path}")

    # ---------------- Initialize W&B ----------------
    wandb_enabled = bool((cfg.get("wandb", {}) or {}).get("enabled", False))
    if wandb_enabled:
        os.environ.setdefault("WANDB_DIR", str(root / "runs" / "wandb"))
        wandb.init(
            project="PCOR-Tracking",
            entity=(cfg.get("wandb", {}) or {}).get("entity", None),
            config={
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": cfg.get("lr", 1e-4),
                "lambda_det": lam_det,
                "lambda_trk": lam_trk,
                "temperature": temp,
                "roi_out_size": roi_out,
                "proposal_source": proposal_source,
            },
            name=(cfg.get("wandb", {}) or {}).get("name", "training_proposal_multimodal"),
        )

    # ---------------- Train Loop ----------------
    runs_dir = resolve_path(args.runs_dir or cfg.get("runs_dir", "runs_multimodal"), root)
    runs_dir.mkdir(parents=True, exist_ok=True)

    warmup_det_epochs = int(cfg.get("det_warmup_epochs", 0))

    for ep in range(1, epochs + 1):
        stage1 = two_stage_epochs > 0 and ep <= two_stage_epochs
        # Unfreeze YOLO at stage2 start
        if two_stage_epochs > 0 and ep == two_stage_epochs + 1 and not freeze_yolo:
            _set_requires_grad(model, True)
            model.train()

        # stage-wise loss scheduling
        if stage1:
            lam_det_eff = 0.0
            lam_trk_eff = lam_trk
        else:
            lam_det_eff = lam_det
            stage2_ep = ep - max(0, two_stage_epochs)
            lam_trk_eff = 0.0 if (warmup_det_epochs > 0 and stage2_ep <= warmup_det_epochs) else lam_trk

        finetune_yolo_with_track_eff = finetune_yolo_with_track and (not stage1)
        pbar = tqdm(dl, desc=f"epoch {ep}/{epochs}")
        for batch in pbar:
            img0 = batch["img0"].to(device)
            img1 = batch["img1"].to(device)
            gt0 = batch["gt0"].to(device)  # [N0,6] (b,cls,x1,y1,x2,y2) pixels
            gt1 = batch["gt1"].to(device)
            ids0 = to_device(batch.get("ids0", None), device)
            ids1 = to_device(batch.get("ids1", None), device)
            vis0 = to_device(batch.get("vis0", None), device)
            vis1 = to_device(batch.get("vis1", None), device)
            batch_meta0 = batch.get("meta0", []) or []
            batch_meta1 = batch.get("meta1", []) or []
            batch_lidar0 = batch.get("lidar0", []) or []
            batch_lidar1 = batch.get("lidar1", []) or []
            batch_lidar_uv0 = batch.get("lidar_uv0", []) or []
            batch_lidar_uv1 = batch.get("lidar_uv1", []) or []

            # Paper ROI focus: crop around GT boxes then resize back to imgsz.
            if roi_enabled:
                img0, gt0 = apply_roi_crop_batch(img0, gt0, roi_pad_ratio, roi_min_size)
                img1, gt1 = apply_roi_crop_batch(img1, gt1, roi_pad_ratio, roi_min_size)

            opt.zero_grad(set_to_none=True)

            # ---- YOLO forward to get feature maps (and optionally preds) ----
            pred0 = model(img0)
            feat0 = feat_hook.feat
            pred1 = model(img1)
            feat1 = feat_hook.feat

            if feat0 is None or feat1 is None:
                raise RuntimeError(
                    f"Hook at '{hook_path}' captured None during training. "
                    f"Try another hook (model.14/15/17/18/20)."
                )

            # ---- Detection loss (ONLY if lam_det_eff > 0) ----
            det_loss = torch.tensor(0.0, device=device)
            if lam_det_eff > 0.0:
                if det_loss_mode == "paper_ablation":
                    if det_module is None:
                        raise RuntimeError("Detect module not found; cannot compute paper det loss.")
                    det_loss0 = paper_det_loss(pred0, gt0, det_module)
                    det_loss1 = paper_det_loss(pred1, gt1, det_module)
                else:
                    det_loss0 = ultralytics_det_loss(model, pred0, img0, gt0)
                    det_loss1 = ultralytics_det_loss(model, pred1, img1, gt1)
                det_loss = det_loss0 + det_loss1

            # ---- Proposal-centric multimodal refinement ----
            tfeat0 = feat0 if finetune_yolo_with_track_eff else feat0.detach()
            tfeat1 = feat1 if finetune_yolo_with_track_eff else feat1.detach()

            proposal_loss = det_loss.new_tensor(0.0)
            ranking_loss = det_loss.new_tensor(0.0)
            gate_target_loss = det_loss.new_tensor(0.0)
            edge_loss = det_loss.new_tensor(0.0)
            nce_loss = det_loss.new_tensor(0.0)
            margin_loss = det_loss.new_tensor(0.0)
            circle = det_loss.new_tensor(0.0)
            triplet = det_loss.new_tensor(0.0)
            supcon = det_loss.new_tensor(0.0)
            pos_mse = det_loss.new_tensor(0.0)
            pos_huber = det_loss.new_tensor(0.0)
            id_loss = det_loss.new_tensor(0.0)
            temporal_loss = det_loss.new_tensor(0.0)
            survival_loss = det_loss.new_tensor(0.0)
            reappearance_loss = det_loss.new_tensor(0.0)
            next_box_loss = det_loss.new_tensor(0.0)
            permanence_loss = det_loss.new_tensor(0.0)
            track_loss = det_loss.new_tensor(0.0)
            pairs: list[tuple[int, int]] = []
            pairs_supervised: list[tuple[int, int]] = []

            with torch.no_grad():
                if proposal_source == "detector":
                    det_results0 = yolo.predict(
                        source=img0,
                        verbose=False,
                        device=device_str,
                        conf=proposal_head_conf,
                        iou=proposal_head_iou,
                    )
                    det_results1 = yolo.predict(
                        source=img1,
                        verbose=False,
                        device=device_str,
                        conf=proposal_head_conf,
                        iou=proposal_head_iou,
                    )
                    proposals0 = limit_proposals_per_image(
                        results_to_proposals(det_results0, device),
                        max_per_image=proposal_head_max_per_image,
                    )
                    proposals1 = limit_proposals_per_image(
                        results_to_proposals(det_results1, device),
                        max_per_image=proposal_head_max_per_image,
                    )
                else:
                    proposals0 = gt_to_proposals(gt0)
                    proposals1 = gt_to_proposals(gt1)

            gt_ids0 = packed_to_vector(ids0, gt0.shape[0])
            gt_ids1 = packed_to_vector(ids1, gt1.shape[0])
            gt_vis0 = packed_to_vector(vis0, gt0.shape[0])
            gt_vis1 = packed_to_vector(vis1, gt1.shape[0])

            assign0, _ = assign_proposals_to_gt(proposals0, gt0, gt_ids0, gt_vis0, int(img0.shape[0]), proposal_assign_iou)
            assign1, _ = assign_proposals_to_gt(proposals1, gt1, gt_ids1, gt_vis1, int(img1.shape[0]), proposal_assign_iou)

            lidar_stats0 = gather_lidar_stats(proposals0, batch_meta0, batch_lidar0, batch_lidar_uv0, device)
            lidar_stats1 = gather_lidar_stats(proposals1, batch_meta1, batch_lidar1, batch_lidar_uv1, device)

            out0 = proposal_head.multimodal_forward(
                tfeat0,
                proposals0.boxes,
                proposal_scores=proposals0.scores,
                lidar_stats=lidar_stats0,
            )
            out1_seed = proposal_head.multimodal_forward(
                tfeat1,
                proposals1.boxes,
                proposal_scores=proposals1.scores,
                lidar_stats=lidar_stats1,
            )
            pairs = build_proposal_history_pairs(out0["meta"], out1_seed["meta"], assign0, assign1)
            pairs_supervised = pairs
            history1, history1_mask = build_history_bank(
                out0["refined_features"].detach(),
                next_count=out1_seed["meta"].shape[0],
                pairs=pairs,
                history_len=temporal_history,
            )
            out1 = proposal_head.multimodal_forward(
                tfeat1,
                proposals1.boxes,
                proposal_scores=proposals1.scores,
                lidar_stats=lidar_stats1,
                history=history1,
                history_mask=history1_mask,
            )

            e0 = out0["refined_features"]
            e1 = out1["refined_features"]

            def _proposal_losses(
                out: dict[str, torch.Tensor],
                proposals: ProposalSet,
                gt: torch.Tensor,
                assign: dict[str, torch.Tensor],
                *,
                use_lidar: bool,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                if len(proposals) == 0:
                    zero = det_loss.new_tensor(0.0)
                    return zero, zero, zero, zero, zero
                matched = assign["gt_index"] >= 0
                score_loss = F.binary_cross_entropy_with_logits(out["score_logits"], matched.float())
                ranking_loss_local = det_loss.new_tensor(0.0)
                if proposal_ranking_lambda > 0.0:
                    rank_weights = None
                    if proposal_visibility_loss_weights is not None:
                        rank_weights = visibility_weight_lookup(
                            assign["vis"].clamp(min=0),
                            proposal_visibility_loss_weights,
                            dtype=out["score_logits"].dtype,
                        )
                    ranking_loss_local = proposal_ranking_loss(
                        out["score_logits"],
                        proposals.boxes,
                        proposals.scores,
                        matched,
                        margin=proposal_ranking_margin,
                        max_pairs_per_group=proposal_ranking_max_pairs,
                        positive_weights=rank_weights,
                        use_detector_score=proposal_ranking_use_detector_score,
                    )
                box_loss_local = det_loss.new_tensor(0.0)
                if matched.any():
                    gt_boxes = gt[assign["gt_index"][matched], 2:6]
                    delta_tgt = encode_box_deltas(proposals.boxes[matched, 2:6], gt_boxes)
                    box_loss_local = F.smooth_l1_loss(out["box_deltas"][matched], delta_tgt, beta=1.0)
                vis_loss_local = det_loss.new_tensor(0.0)
                gate_loss_local = det_loss.new_tensor(0.0)
                vis_targets = visibility_targets_from_assignment(assign["vis"], matched)
                if vis_targets is not None and matched.any():
                    vis_known = matched & (vis_targets > 0)
                    vis_mask = vis_known if proposal_visibility_ignore_unknown else matched
                    if vis_mask.any():
                        vis_losses = F.cross_entropy(
                            out["visibility_logits"][vis_mask],
                            vis_targets[vis_mask],
                            reduction="none",
                        )
                        vis_weights = visibility_weight_lookup(
                            vis_targets[vis_mask],
                            proposal_visibility_loss_weights,
                            dtype=vis_losses.dtype,
                        )
                        vis_loss_local = weighted_loss_mean(vis_losses, vis_weights)
                    if proposal_gate_target_lambda > 0.0 and vis_known.any():
                        gate_target = visibility_tokens_to_prior(
                            vis_targets[vis_known],
                            use_lidar=use_lidar,
                            num_bins=out["visibility_logits"].shape[1],
                            dtype=out["fusion_gate"].dtype,
                        )
                        gate_losses = F.kl_div(
                            out["fusion_gate"][vis_known].clamp(min=1e-6).log(),
                            gate_target,
                            reduction="none",
                        )
                        gate_losses = gate_losses.sum(dim=1)
                        gate_weights = visibility_weight_lookup(
                            vis_targets[vis_known],
                            proposal_gate_target_weights,
                            dtype=gate_losses.dtype,
                        )
                        gate_loss_local = weighted_loss_mean(gate_losses, gate_weights)
                return score_loss, box_loss_local, vis_loss_local, gate_loss_local, ranking_loss_local

            score_loss0, box_loss0, vis_loss0, gate_loss0, ranking_loss0 = _proposal_losses(
                out0,
                proposals0,
                gt0,
                assign0,
                use_lidar=bool(batch_lidar0 is not None),
            )
            score_loss1, box_loss1, vis_loss1, gate_loss1, ranking_loss1 = _proposal_losses(
                out1,
                proposals1,
                gt1,
                assign1,
                use_lidar=bool(batch_lidar1 is not None),
            )
            gate_target_loss = gate_loss0 + gate_loss1
            ranking_loss = ranking_loss0 + ranking_loss1
            proposal_loss = (
                proposal_score_lambda * (score_loss0 + score_loss1)
                + proposal_box_lambda * (box_loss0 + box_loss1)
                + proposal_visibility_lambda * (vis_loss0 + vis_loss1)
                + proposal_gate_target_lambda * gate_target_loss
                + proposal_ranking_lambda * ranking_loss
            )

            temporal_loss = (
                positive_pair_loss(e0, e1, pairs_supervised, mode="huber", delta=pos_huber_delta)
                if len(pairs_supervised) > 0
                else det_loss.new_tensor(0.0)
            )
            track_loss = track_temporal_lambda * temporal_loss

            if permanence_enabled and (
                permanence_survival_lambda > 0.0
                or permanence_reappearance_lambda > 0.0
                or permanence_next_box_lambda > 0.0
            ):
                survival_tgt, next_gt_idx, reappear_mask = build_permanence_targets(
                    proposals0,
                    assign0,
                    proposals1,
                    assign1,
                    gt1,
                    gt_ids1,
                )
                if survival_tgt.numel() > 0:
                    pos_weight = survival_tgt.new_tensor(max(1.0, permanence_pos_weight))
                    survival_loss = F.binary_cross_entropy_with_logits(
                        out0["survival_logits"],
                        survival_tgt,
                        pos_weight=pos_weight,
                    )
                next_mask = next_gt_idx >= 0
                if next_mask.any():
                    next_boxes = gt1[next_gt_idx[next_mask], 2:6]
                    next_delta_tgt = encode_box_deltas(proposals0.boxes[next_mask, 2:6], next_boxes)
                    next_box_loss = F.smooth_l1_loss(out0["next_box_deltas"][next_mask], next_delta_tgt, beta=1.0)
                if reappear_mask.any():
                    reappearance_loss = F.binary_cross_entropy_with_logits(
                        out0["survival_logits"][reappear_mask],
                        torch.ones_like(out0["survival_logits"][reappear_mask]),
                    )
                    if (reappear_mask & next_mask).any():
                        missed_mask = reappear_mask & next_mask
                        missed_boxes = gt1[next_gt_idx[missed_mask], 2:6]
                        missed_delta_tgt = encode_box_deltas(proposals0.boxes[missed_mask, 2:6], missed_boxes)
                        reappearance_loss = reappearance_loss + F.smooth_l1_loss(
                            out0["next_box_deltas"][missed_mask],
                            missed_delta_tgt,
                            beta=1.0,
                        )
                permanence_loss = (
                    permanence_survival_lambda * survival_loss
                    + permanence_reappearance_lambda * reappearance_loss
                    + permanence_next_box_lambda * next_box_loss
                )

            if id_cls_lambda > 0.0:
                prop_ids0 = assign0["ids"]
                prop_ids1 = assign1["ids"]
                logits0 = proposal_head.id_logits(e0)
                logits1 = proposal_head.id_logits(e1)
                if logits0 is not None and logits1 is not None:
                    num_ids = int(cfg.get("id_classification", {}).get("num_ids", 0))
                    valid0 = prop_ids0 >= 0
                    valid1 = prop_ids1 >= 0
                    if num_ids > 0:
                        valid0 = valid0 & (prop_ids0 < num_ids)
                        valid1 = valid1 & (prop_ids1 < num_ids)
                    if valid0.any():
                        id_loss = id_loss + F.cross_entropy(logits0[valid0], prop_ids0[valid0])
                    if valid1.any():
                        id_loss = id_loss + F.cross_entropy(logits1[valid1], prop_ids1[valid1])

            norm_loss = emb_norm_loss(e0, target=emb_norm_target) + emb_norm_loss(e1, target=emb_norm_target)
            vicreg_var = (
                vicreg_var_loss(torch.cat([e0, e1], dim=0), target=vicreg_std_target, eps=vicreg_eps)
                if vicreg_var_lambda > 0.0
                else e0.new_tensor(0.0)
            )
            vicreg_cov = (
                vicreg_cov_loss(torch.cat([e0, e1], dim=0))
                if vicreg_cov_lambda > 0.0
                else e0.new_tensor(0.0)
            )

            loss = to_scalar_loss(
                lam_det_eff * det_loss
                + proposal_loss
                + lam_trk_eff * track_loss
                + permanence_loss
                + contrastive_lambda * (nce_loss + margin_loss)
                + circle_lambda * circle
                + hard_triplet_lambda * triplet
                + supcon_lambda * supcon
                + pos_mse_lambda * pos_mse
                + pos_huber_lambda * pos_huber
                + id_cls_lambda * id_loss
                + emb_norm_lambda * norm_loss
                + vicreg_var_lambda * vicreg_var
                + vicreg_cov_lambda * vicreg_cov,
                device,
            )
            loss.backward()
            opt.step()

            pbar.set_postfix(
                det=float(det_loss.detach().cpu()),
                prop=float(proposal_loss.detach().cpu()),
                rank=float(ranking_loss.detach().cpu()),
                gate=float(gate_target_loss.detach().cpu()),
                trk=float(track_loss.detach().cpu()),
                perm=float(permanence_loss.detach().cpu()),
                loss=float(loss.detach().cpu()),
                pairs=len(pairs_supervised),
                lam_det=lam_det_eff,
                lam_trk=lam_trk_eff,
            )

            if wandb_enabled:
                wandb.log({
                    "train_loss": loss.item(),
                    "det_loss": det_loss.item(),
                    "proposal_loss": float(proposal_loss.detach().cpu()),
                    "ranking_loss": float(ranking_loss.detach().cpu()),
                    "gate_target_loss": float(gate_target_loss.detach().cpu()),
                    "track_loss": track_loss.item(),
                    "permanence_loss": float(permanence_loss.detach().cpu()),
                    "survival_loss": float(survival_loss.detach().cpu()),
                    "reappearance_loss": float(reappearance_loss.detach().cpu()),
                    "next_box_loss": float(next_box_loss.detach().cpu()),
                    "temporal_loss": float(temporal_loss.detach().cpu()),
                    "pairs_total": len(pairs),
                    "pairs_supervised": len(pairs_supervised),
                    "nce_loss": float(nce_loss.detach().cpu()),
                    "margin_loss": float(margin_loss.detach().cpu()),
                    "circle_loss": float(circle.detach().cpu()),
                    "hard_triplet_loss": float(triplet.detach().cpu()),
                    "supcon_loss": float(supcon.detach().cpu()),
                    "pos_mse_loss": float(pos_mse.detach().cpu()),
                    "pos_huber_loss": float(pos_huber.detach().cpu()),
                    "id_cls_loss": float(id_loss.detach().cpu()),
                    "norm_loss": float(norm_loss.detach().cpu()),
                    "vicreg_var_loss": float(vicreg_var.detach().cpu()),
                    "vicreg_cov_loss": float(vicreg_cov.detach().cpu()),
                })

        torch.save(
            {"yolo": model.state_dict(), "proposal_head": proposal_head.state_dict(), "cfg": cfg},
            str(runs_dir / f"ckpt_ep{ep}.pt"),
        )

        if wandb_enabled:
            wandb.log({"epoch": ep})

    feat_hook.close()
    if wandb_enabled:
        wandb.finish()


if __name__ == "__main__":
    main()
