from __future__ import annotations

from dataclasses import dataclass

import torch
from torchvision.ops import batched_nms


@dataclass
class ProposalSet:
    boxes: torch.Tensor
    scores: torch.Tensor

    def to(self, device: torch.device | str) -> "ProposalSet":
        return ProposalSet(boxes=self.boxes.to(device), scores=self.scores.to(device))

    @property
    def device(self) -> torch.device:
        return self.boxes.device

    def __len__(self) -> int:
        return int(self.boxes.shape[0])


def empty_proposals(device: torch.device | None = None) -> ProposalSet:
    kwargs = {"device": device} if device is not None else {}
    return ProposalSet(
        boxes=torch.zeros((0, 6), dtype=torch.float32, **kwargs),
        scores=torch.zeros((0,), dtype=torch.float32, **kwargs),
    )


def gt_to_proposals(gt: torch.Tensor, score: float = 1.0) -> ProposalSet:
    if gt.numel() == 0:
        return empty_proposals(gt.device)
    scores = torch.full((gt.shape[0],), float(score), dtype=torch.float32, device=gt.device)
    return ProposalSet(boxes=gt[:, :6].float(), scores=scores)


def results_to_proposals(results, device: torch.device) -> ProposalSet:
    rows = []
    scores = []
    for bi, result in enumerate(results):
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.xyxy.numel() == 0:
            continue
        xyxy = boxes.xyxy.to(device)
        cls = boxes.cls.to(device).view(-1, 1).float()
        score = boxes.conf.to(device).view(-1).float()
        bcol = torch.full((xyxy.shape[0], 1), float(bi), device=device)
        rows.append(torch.cat([bcol, cls, xyxy], dim=1))
        scores.append(score)
    if not rows:
        return empty_proposals(device)
    return ProposalSet(boxes=torch.cat(rows, dim=0), scores=torch.cat(scores, dim=0))


def limit_proposals_per_image(proposals: ProposalSet, max_per_image: int = 0) -> ProposalSet:
    if max_per_image <= 0 or len(proposals) == 0:
        return proposals

    keep_rows = []
    batch_ids = proposals.boxes[:, 0].long()
    for batch_id in batch_ids.unique(sorted=True).tolist():
        idx = torch.where(batch_ids == int(batch_id))[0]
        if idx.numel() > max_per_image:
            order = torch.argsort(proposals.scores[idx], descending=True)[:max_per_image]
            idx = idx[order]
        keep_rows.append(idx)

    if not keep_rows:
        return empty_proposals(proposals.device)

    keep = torch.cat(keep_rows, dim=0)
    return ProposalSet(boxes=proposals.boxes[keep], scores=proposals.scores[keep])


def proposal_nms_indices(
    proposals: ProposalSet,
    iou_threshold: float = 0.0,
    max_per_image: int = 0,
) -> torch.Tensor:
    if len(proposals) == 0:
        return torch.zeros((0,), dtype=torch.long, device=proposals.device)

    keep_rows = []
    batch_ids = proposals.boxes[:, 0].long()
    for batch_id in batch_ids.unique(sorted=True).tolist():
        idx = torch.where(batch_ids == int(batch_id))[0]
        if idx.numel() == 0:
            continue
        if iou_threshold > 0.0:
            keep_local = batched_nms(
                proposals.boxes[idx, 2:6].float(),
                proposals.scores[idx].float(),
                proposals.boxes[idx, 1].long(),
                float(iou_threshold),
            )
            idx = idx[keep_local]
        if max_per_image > 0 and idx.numel() > max_per_image:
            order = torch.argsort(proposals.scores[idx], descending=True)[:max_per_image]
            idx = idx[order]
        keep_rows.append(idx)

    if not keep_rows:
        return torch.zeros((0,), dtype=torch.long, device=proposals.device)
    return torch.cat(keep_rows, dim=0)


def nms_proposals_per_image(
    proposals: ProposalSet,
    iou_threshold: float = 0.0,
    max_per_image: int = 0,
) -> ProposalSet:
    keep = proposal_nms_indices(proposals, iou_threshold=iou_threshold, max_per_image=max_per_image)
    if keep.numel() == 0:
        return empty_proposals(proposals.device)
    return ProposalSet(boxes=proposals.boxes[keep], scores=proposals.scores[keep])


def append_proposals(base: ProposalSet, extra: ProposalSet) -> ProposalSet:
    if len(extra) == 0:
        return base
    if len(base) == 0:
        return extra
    return ProposalSet(
        boxes=torch.cat([base.boxes, extra.boxes.to(base.device)], dim=0),
        scores=torch.cat([base.scores, extra.scores.to(base.device)], dim=0),
    )


def memory_rescue_proposals(
    current: ProposalSet,
    memory_slots,
    *,
    max_per_image: int = 2,
    suppress_iou: float = 0.35,
    suppress_score_floor: float = 0.05,
    min_score: float = 0.02,
    score_decay: float = 0.75,
    max_age: int = 2,
    nms_iou: float = 0.5,
) -> ProposalSet:
    """Generate a small set of proposal candidates from short-term memory.

    Slots may contain either `memory_boxes` (next-frame box predictions) or
    `boxes` (fallback current-frame boxes), plus optional `scores` and
    `survival_scores`.
    """
    device = current.device
    if max_per_image <= 0 or memory_slots is None or len(memory_slots) == 0:
        return empty_proposals(device)

    candidate_boxes = []
    candidate_scores = []
    for age, slot in enumerate(list(memory_slots)[: max(1, int(max_age))]):
        boxes = slot.get("memory_boxes", slot.get("boxes"))
        if boxes is None or boxes.numel() == 0:
            continue
        boxes = boxes.to(device).float().clone()
        scores = slot.get("scores")
        if scores is None or scores.numel() == 0:
            scores = torch.ones((boxes.shape[0],), dtype=torch.float32, device=device)
        else:
            scores = scores.to(device).float().view(-1)
        survival = slot.get("survival_scores")
        if survival is not None and survival.numel() > 0:
            scores = scores * survival.to(device).float().view(-1).clamp(0.0, 1.0)
        scores = scores * (float(score_decay) ** (age + 1))
        keep = scores >= float(min_score)
        if keep.any():
            candidate_boxes.append(boxes[keep])
            candidate_scores.append(scores[keep])

    if not candidate_boxes:
        return empty_proposals(device)

    boxes = torch.cat(candidate_boxes, dim=0)
    scores = torch.cat(candidate_scores, dim=0)

    if len(current) > 0 and suppress_iou > 0.0:
        keep = torch.ones((boxes.shape[0],), dtype=torch.bool, device=device)
        for cls in boxes[:, 1].long().unique(sorted=True).tolist():
            cand_idx = torch.where(boxes[:, 1].long() == int(cls))[0]
            cur_idx = torch.where(current.boxes[:, 1].long() == int(cls))[0]
            if cand_idx.numel() == 0 or cur_idx.numel() == 0:
                continue
            overlap = box_iou_xyxy(boxes[cand_idx, 2:6], current.boxes[cur_idx, 2:6])
            best_iou, best_cur = overlap.max(dim=1)
            best_cur_scores = current.scores[cur_idx][best_cur]
            suppress = (best_iou >= float(suppress_iou)) & (best_cur_scores >= float(suppress_score_floor))
            keep[cand_idx] &= ~suppress
        boxes = boxes[keep]
        scores = scores[keep]
        if boxes.numel() == 0:
            return empty_proposals(device)

    proposals = ProposalSet(boxes=boxes, scores=scores)
    if nms_iou > 0.0 or max_per_image > 0:
        proposals = nms_proposals_per_image(proposals, iou_threshold=float(nms_iou), max_per_image=int(max_per_image))
    return proposals


def packed_to_vector(packed: torch.Tensor | None, expected_rows: int) -> torch.Tensor | None:
    if packed is None or packed.numel() == 0:
        return None
    if packed.ndim == 2 and packed.shape[1] >= 2 and packed.shape[0] == expected_rows:
        return packed[:, 1].long()
    if packed.ndim == 1 and packed.shape[0] == expected_rows:
        return packed.long()
    return None


def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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


def visibility_bucket(token: int) -> str:
    mapping = {
        -1: "unknown",
        0: "unknown",
        1: "v0_40",
        2: "v40_60",
        3: "v60_80",
        4: "v80_100",
    }
    return mapping.get(int(token), f"token_{int(token)}")


def assign_proposals_to_gt(
    proposals: ProposalSet,
    gt: torch.Tensor,
    gt_ids: torch.Tensor | None,
    gt_vis: torch.Tensor | None,
    batch_size: int,
    iou_thres: float,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    device = proposals.device
    num_prop = len(proposals)
    assigned_gt = torch.full((num_prop,), -1, dtype=torch.long, device=device)
    assigned_ids = torch.full((num_prop,), -1, dtype=torch.long, device=device)
    assigned_vis = torch.full((num_prop,), -1, dtype=torch.long, device=device)
    assigned_iou = torch.zeros((num_prop,), dtype=torch.float32, device=device)
    counts = {"gt_total": 0, "proposal_total": 0, "matched_gt": 0, "matched_proposal": 0}

    for b in range(batch_size):
        p_idx = torch.where(proposals.boxes[:, 0].long() == b)[0]
        g_idx = torch.where(gt[:, 0].long() == b)[0]
        counts["proposal_total"] += int(p_idx.numel())
        counts["gt_total"] += int(g_idx.numel())
        if p_idx.numel() == 0 or g_idx.numel() == 0:
            continue

        prop_boxes = proposals.boxes[p_idx, 2:6].float()
        prop_cls = proposals.boxes[p_idx, 1].long()
        gt_boxes = gt[g_idx, 2:6].float()
        gt_cls = gt[g_idx, 1].long()
        iou = box_iou_xyxy(prop_boxes, gt_boxes)

        candidates: list[tuple[float, int, int]] = []
        for pi in range(prop_boxes.shape[0]):
            cls_mask = gt_cls == prop_cls[pi]
            if not cls_mask.any():
                continue
            valid_j = torch.where(cls_mask)[0]
            for gj in valid_j.tolist():
                score = float(iou[pi, gj].item())
                if score >= iou_thres:
                    candidates.append((score, pi, gj))
        candidates.sort(key=lambda x: x[0], reverse=True)

        matched_p: set[int] = set()
        matched_g: set[int] = set()
        for score, pi, gj in candidates:
            if pi in matched_p or gj in matched_g:
                continue
            prop_global = int(p_idx[pi].item())
            gt_global = int(g_idx[gj].item())
            assigned_gt[prop_global] = gt_global
            assigned_iou[prop_global] = score
            if gt_ids is not None and gt_global < gt_ids.shape[0]:
                assigned_ids[prop_global] = int(gt_ids[gt_global].item())
            if gt_vis is not None and gt_global < gt_vis.shape[0]:
                assigned_vis[prop_global] = int(gt_vis[gt_global].item())
            matched_p.add(pi)
            matched_g.add(gj)
            counts["matched_proposal"] += 1
            counts["matched_gt"] += 1

    return {
        "gt_index": assigned_gt,
        "ids": assigned_ids,
        "vis": assigned_vis,
        "iou": assigned_iou,
    }, counts


def encode_box_deltas(proposals_xyxy: torch.Tensor, gt_xyxy: torch.Tensor) -> torch.Tensor:
    px1, py1, px2, py2 = proposals_xyxy.unbind(dim=1)
    gx1, gy1, gx2, gy2 = gt_xyxy.unbind(dim=1)

    pw = (px2 - px1).clamp(min=1.0)
    ph = (py2 - py1).clamp(min=1.0)
    gw = (gx2 - gx1).clamp(min=1.0)
    gh = (gy2 - gy1).clamp(min=1.0)

    pcx = (px1 + px2) * 0.5
    pcy = (py1 + py2) * 0.5
    gcx = (gx1 + gx2) * 0.5
    gcy = (gy1 + gy2) * 0.5

    dx = (gcx - pcx) / pw
    dy = (gcy - pcy) / ph
    dw = torch.log(gw / pw)
    dh = torch.log(gh / ph)
    return torch.stack([dx, dy, dw, dh], dim=1)


def apply_box_deltas(proposals_xyxy: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    if proposals_xyxy.numel() == 0:
        return proposals_xyxy.clone()

    px1, py1, px2, py2 = proposals_xyxy.unbind(dim=1)
    pw = (px2 - px1).clamp(min=1.0)
    ph = (py2 - py1).clamp(min=1.0)
    pcx = (px1 + px2) * 0.5
    pcy = (py1 + py2) * 0.5

    dx, dy, dw, dh = deltas.unbind(dim=1)
    gx = pcx + dx * pw
    gy = pcy + dy * ph
    gw = pw * torch.exp(dw.clamp(min=-4.0, max=4.0))
    gh = ph * torch.exp(dh.clamp(min=-4.0, max=4.0))

    x1 = gx - gw * 0.5
    y1 = gy - gh * 0.5
    x2 = gx + gw * 0.5
    y2 = gy + gh * 0.5
    return torch.stack([x1, y1, x2, y2], dim=1)


def proposal_center_distance(meta0: torch.Tensor, meta1: torch.Tensor) -> torch.Tensor:
    c0 = 0.5 * (meta0[:, 2:4] + meta0[:, 4:6])
    c1 = 0.5 * (meta1[:, 2:4] + meta1[:, 4:6])
    return torch.cdist(c0, c1, p=2.0)
