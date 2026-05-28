# pcor/losses.py
from __future__ import annotations
import torch
import torch.nn.functional as F

def iou_xyxy_torch(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # a: [N,4], b:[M,4] -> [N,M]
    ax1, ay1, ax2, ay2 = a[:,0:1], a[:,1:2], a[:,2:3], a[:,3:4]
    bx1, by1, bx2, by2 = b[:,0], b[:,1], b[:,2], b[:,3]
    ix1 = torch.maximum(ax1, bx1)
    iy1 = torch.maximum(ay1, by1)
    ix2 = torch.minimum(ax2, bx2)
    iy2 = torch.minimum(ay2, by2)
    iw = torch.clamp(ix2 - ix1, min=0)
    ih = torch.clamp(iy2 - iy1, min=0)
    inter = iw * ih
    area_a = torch.clamp(ax2 - ax1, min=0) * torch.clamp(ay2 - ay1, min=0)
    area_b = torch.clamp(bx2 - bx1, min=0) * torch.clamp(by2 - by1, min=0)
    union = area_a + area_b - inter + eps
    return inter / union

def build_pseudo_matches(
    meta0: torch.Tensor,
    meta1: torch.Tensor,
    iou_th: float,
    ids0: torch.Tensor | None = None,
    ids1: torch.Tensor | None = None,
    ids_only: bool = False,
) -> list[tuple[int, int]]:
    """Build positive matches between two consecutive frames.

    Inputs:
      - meta0/meta1: [K,6] = (b, cls, x1, y1, x2, y2) flattened across batch.
      - iou_th: IoU threshold for the fallback matcher.
      - ids0/ids1 (optional): [K,2] = (b, track_id) flattened across batch.

    Behavior:
      1) If valid track IDs exist for a given batch item, match by track_id first.
         (If duplicates exist, break ties by IoU.)
      2) For remaining boxes (or if ids are unavailable), fall back to IoU-based matching
         within same class, unless ids_only=True.
    """
    matches = []
    if meta0.numel() == 0 or meta1.numel() == 0:
        return matches

    for bi in meta0[:,0].unique().tolist():
        bi = int(bi)
        idx0 = (meta0[:,0] == bi).nonzero(as_tuple=False).flatten()
        idx1 = (meta1[:,0] == bi).nonzero(as_tuple=False).flatten()
        if idx0.numel() == 0 or idx1.numel() == 0:
            continue
        cls0 = meta0[idx0, 1].long()
        cls1 = meta1[idx1, 1].long()

        box0 = meta0[idx0, 2:6]
        box1 = meta1[idx1, 2:6]
        iou = iou_xyxy_torch(box0, box1)  # [n0,n1]

        matched0 = torch.zeros((idx0.numel(),), dtype=torch.bool, device=meta0.device)
        matched1 = torch.zeros((idx1.numel(),), dtype=torch.bool, device=meta0.device)

        # ---- 1) ID-based matches (preferred) ----
        if ids0 is not None and ids1 is not None and ids0.numel() > 0 and ids1.numel() > 0:
            # ids*: [K,2] = (b, id)
            id0_idx = (ids0[:, 0] == bi).nonzero(as_tuple=False).flatten()
            id1_idx = (ids1[:, 0] == bi).nonzero(as_tuple=False).flatten()
            if id0_idx.numel() > 0 and id1_idx.numel() > 0:
                # Build local id arrays aligned to idx0/idx1 order.
                # We assume collate packs ids in the same order as GT packing.
                # So ids0 for this batch should align 1-to-1 with idx0.
                local_ids0 = ids0[id0_idx, 1].long()
                local_ids1 = ids1[id1_idx, 1].long()

                # Only consider valid ids (>=0)
                valid0 = local_ids0 >= 0
                valid1 = local_ids1 >= 0
                if valid0.any() and valid1.any() and local_ids0.numel() == idx0.numel() and local_ids1.numel() == idx1.numel():
                    # Map id -> candidate indices in frame1
                    id_to_j = {}
                    for j in range(local_ids1.numel()):
                        tid = int(local_ids1[j].item())
                        if tid < 0:
                            continue
                        id_to_j.setdefault(tid, []).append(j)

                    for i in range(local_ids0.numel()):
                        tid = int(local_ids0[i].item())
                        if tid < 0:
                            continue
                        if tid not in id_to_j:
                            continue

                        # Candidates in frame1 with same id
                        cand_js = id_to_j[tid]
                        # break ties by IoU, and also keep class-consistent
                        c = cls0[i].item()
                        best = None
                        best_iou = -1.0
                        for j in cand_js:
                            if matched1[j]:
                                continue
                            if cls1[j].item() != c:
                                continue
                            v = float(iou[i, j].item())
                            if v > best_iou:
                                best_iou = v
                                best = j
                        if best is not None:
                            matches.append((int(idx0[i].item()), int(idx1[best].item())))
                            matched0[i] = True
                            matched1[best] = True

        # ---- 2) IoU fallback for remaining boxes ----
        if ids_only:
            continue
        for i in range(idx0.numel()):
            if matched0[i]:
                continue
            c = cls0[i].item()
            mask = (cls1 == c)
            if mask.sum() == 0:
                continue
            # mask out already matched targets
            m_idx = mask.nonzero(as_tuple=False).flatten()
            if m_idx.numel() == 0:
                continue
            # choose best among unmatched
            best_j = None
            best_iou = -1.0
            for j in m_idx.tolist():
                if matched1[j]:
                    continue
                v = float(iou[i, j].item())
                if v > best_iou:
                    best_iou = v
                    best_j = j
            if best_j is not None and best_iou >= iou_th:
                matches.append((int(idx0[i].item()), int(idx1[best_j].item())))
                matched0[i] = True
                matched1[best_j] = True
    return matches

def info_nce_loss(z0: torch.Tensor, z1: torch.Tensor, pairs: list[tuple[int,int]], temperature: float) -> torch.Tensor:
    """
    z0: [K0,D], z1:[K1,D], pairs list indices
    """
    if len(pairs) == 0:
        return z0.new_tensor(0.0)

    i0 = torch.tensor([p[0] for p in pairs], device=z0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=z0.device, dtype=torch.long)

    q = z0[i0]  # [P,D]
    k_pos = z1[i1]  # [P,D]

    # logits against all keys in z1
    logits = (q @ z1.t()) / max(1e-6, temperature)  # [P,K1]
    labels = i1  # positive key index
    return F.cross_entropy(logits, labels)

def smoothness_loss(z0: torch.Tensor, z1: torch.Tensor, pairs: list[tuple[int,int]]) -> torch.Tensor:
    if len(pairs) == 0:
        return z0.new_tensor(0.0)
    i0 = torch.tensor([p[0] for p in pairs], device=z0.device, dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], device=z0.device, dtype=torch.long)
    return F.mse_loss(z0[i0], z1[i1])


def proposal_ranking_loss(
    score_logits: torch.Tensor,
    proposal_meta: torch.Tensor,
    proposal_scores: torch.Tensor | None,
    matched: torch.Tensor,
    *,
    margin: float = 0.0,
    max_pairs_per_group: int = 256,
    positive_weights: torch.Tensor | None = None,
    use_detector_score: bool = True,
) -> torch.Tensor:
    """Pairwise ranking loss for detector-driven proposal refinement.

    AP is controlled by whether true proposals rank ahead of false proposals.
    BCE gives each proposal an independent target; this loss adds a direct
    within-image, within-class ordering signal.
    """
    if score_logits.numel() == 0 or proposal_meta.numel() == 0 or matched.numel() == 0:
        return score_logits.new_tensor(0.0)

    matched = matched.to(device=score_logits.device, dtype=torch.bool)
    if matched.shape[0] != score_logits.shape[0]:
        return score_logits.new_tensor(0.0)

    rank_scores = score_logits.float()
    if use_detector_score and proposal_scores is not None and proposal_scores.numel() == score_logits.numel():
        # Evaluation ranks by head_score * detector_score.  log(detector_score)
        # keeps the same ordering objective without saturating through sigmoid.
        rank_scores = F.logsigmoid(rank_scores) + proposal_scores.to(rank_scores.device).float().clamp(min=1e-6).log()

    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    group_keys = proposal_meta[:, :2].long()
    for key in torch.unique(group_keys, dim=0):
        group = torch.where((group_keys[:, 0] == key[0]) & (group_keys[:, 1] == key[1]))[0]
        if group.numel() < 2:
            continue
        pos = group[matched[group]]
        neg = group[~matched[group]]
        if pos.numel() == 0 or neg.numel() == 0:
            continue

        neg_order = torch.argsort(rank_scores[neg], descending=True)
        neg = neg[neg_order[: max(1, int(max_pairs_per_group))]]
        if pos.numel() * neg.numel() > max(1, int(max_pairs_per_group)):
            pos_order = torch.argsort(rank_scores[pos], descending=False)
            keep_pos = max(1, int(max_pairs_per_group) // max(1, int(neg.numel())))
            pos = pos[pos_order[:keep_pos]]

        pair_loss = F.softplus(float(margin) - rank_scores[pos].unsqueeze(1) + rank_scores[neg].unsqueeze(0))
        losses.append(pair_loss.reshape(-1))
        if positive_weights is not None and positive_weights.numel() == score_logits.numel():
            pos_w = positive_weights.to(pair_loss.device).float()[pos].clamp(min=0.0)
            weights.append(pos_w.unsqueeze(1).expand_as(pair_loss).reshape(-1))

    if not losses:
        return score_logits.new_tensor(0.0)

    loss = torch.cat(losses)
    if not weights:
        return loss.mean()
    weight = torch.cat(weights)
    denom = weight.sum().clamp(min=1e-6)
    return (loss * weight).sum() / denom
