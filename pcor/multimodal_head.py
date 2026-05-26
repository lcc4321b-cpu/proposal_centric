from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .lidar_utils import LIDAR_FEATURE_DIM


def visibility_levels(num_bins: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.linspace(0.0, 1.0, steps=max(1, int(num_bins)), device=device, dtype=dtype)


def visibility_scores_to_prior(vis_score: torch.Tensor, use_lidar: bool) -> torch.Tensor:
    if vis_score.numel() == 0:
        return vis_score.new_zeros((0, 3))

    vis_score = vis_score.reshape(-1, 1).clamp(0.0, 1.0)
    occlusion = 1.0 - vis_score
    if use_lidar:
        prior = torch.cat([vis_score, 0.5 * occlusion, 0.5 * occlusion], dim=1)
    else:
        prior = torch.cat([vis_score, torch.zeros_like(vis_score), occlusion], dim=1)
    return prior / prior.sum(dim=1, keepdim=True).clamp(min=1e-6)


def visibility_tokens_to_prior(
    tokens: torch.Tensor,
    *,
    use_lidar: bool,
    num_bins: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if tokens.numel() == 0:
        dtype = dtype or torch.float32
        return torch.zeros((0, 3), device=tokens.device, dtype=dtype)

    dtype = dtype or torch.float32
    levels = visibility_levels(num_bins, device=tokens.device, dtype=dtype)
    token_idx = tokens.long().clamp(min=0, max=max(0, int(num_bins) - 1))
    vis_score = levels.index_select(0, token_idx)
    return visibility_scores_to_prior(vis_score, use_lidar=use_lidar)


class TemporalProposalMemory(nn.Module):
    def __init__(self, dim: int, enabled: bool = True):
        super().__init__()
        self.enabled = bool(enabled)
        self.cell = nn.GRUCell(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        current: torch.Tensor,
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (not self.enabled) or current.numel() == 0 or history is None or history.numel() == 0:
            return current

        if history.dim() == 2:
            history = history.unsqueeze(1)
        if history_mask is None:
            history_mask = torch.ones(history.shape[:2], dtype=torch.bool, device=history.device)

        hidden = current.clone()
        has_history = history_mask.any(dim=1)
        if not has_history.any():
            return current

        for t in range(history.shape[1]):
            valid = history_mask[:, t]
            if not valid.any():
                continue
            hidden[valid] = self.cell(current[valid], history[valid, t])
        return self.norm(current + hidden)


class ProposalMultimodalHead(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        hcfg = dict(cfg.get("proposal_head", {}) or {})
        self.embed_dim = int(hcfg.get("embed_dim", 128))
        self.fusion_dim = int(hcfg.get("fusion_dim", self.embed_dim))
        self.visibility_bins = int(hcfg.get("visibility_bins", 5))
        self.visibility_gate_alpha = float(hcfg.get("visibility_gate_alpha", 0.35))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = None
        self.img_fusion_proj = None
        self.id_head = None

        self.geo_encoder = nn.Sequential(
            nn.Linear(8, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, self.fusion_dim),
        )
        self.lidar_encoder = nn.Sequential(
            nn.Linear(LIDAR_FEATURE_DIM, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, self.fusion_dim),
        )
        self.visibility_head = nn.Sequential(
            nn.Linear(self.fusion_dim * 3, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, self.visibility_bins),
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(self.fusion_dim * 3, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, 3),
        )
        self.fusion_norm = nn.LayerNorm(self.fusion_dim)
        self.score_head = nn.Sequential(
            nn.Linear(self.fusion_dim, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, 1),
        )
        self.survival_head = nn.Sequential(
            nn.Linear(self.fusion_dim, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, 1),
        )
        self.box_head = nn.Sequential(
            nn.Linear(self.fusion_dim, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, 4),
        )
        self.next_box_head = nn.Sequential(
            nn.Linear(self.fusion_dim, self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.fusion_dim, 4),
        )
        self.temporal_memory = TemporalProposalMemory(
            dim=self.fusion_dim,
            enabled=bool(cfg.get("temporal_memory", {}).get("enabled", False)),
        )

    def _ensure_proj(self, c_in: int, device: torch.device) -> None:
        if self.proj is None:
            self.proj = nn.Linear(c_in, self.embed_dim).to(device)

    def _ensure_img_fusion_proj(self, c_in: int, device: torch.device) -> None:
        if self.img_fusion_proj is None:
            self.img_fusion_proj = nn.Linear(c_in, self.fusion_dim).to(device)

    def _ensure_id_head(self, d_in: int, device: torch.device) -> None:
        num_ids = int(self.cfg.get("id_classification", {}).get("num_ids", 0))
        if num_ids <= 0:
            return
        if self.id_head is None:
            self.id_head = nn.Linear(d_in, num_ids).to(device)

    def roi_features(self, feat: torch.Tensor, boxes: torch.Tensor, out_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if boxes.numel() == 0:
            return torch.zeros((0, self.embed_dim), device=feat.device), boxes[:, :6]

        rois = roi_align(
            feat,
            boxes[:, [0, 2, 3, 4, 5]],
            output_size=out_size,
            spatial_scale=feat.shape[-1] / float(self.cfg["imgsz"]),
            sampling_ratio=-1,
            aligned=True,
        )
        pooled = self.pool(rois).flatten(1)
        self._ensure_proj(pooled.shape[1], feat.device)
        z = F.normalize(self.proj(pooled), dim=1)
        return z, boxes[:, :6]

    def proposal_geo_features(self, meta: torch.Tensor, proposal_scores: torch.Tensor | None = None) -> torch.Tensor:
        if meta.numel() == 0:
            return meta.new_zeros((0, 8))

        x1, y1, x2, y2 = meta[:, 2], meta[:, 3], meta[:, 4], meta[:, 5]
        cx = 0.5 * (x1 + x2) / float(self.cfg["imgsz"])
        cy = 0.5 * (y1 + y2) / float(self.cfg["imgsz"])
        w = (x2 - x1).clamp(min=1.0) / float(self.cfg["imgsz"])
        h = (y2 - y1).clamp(min=1.0) / float(self.cfg["imgsz"])
        area = w * h
        aspect = w / h.clamp(min=1e-6)
        cls = meta[:, 1] / max(1.0, float(self.cfg.get("num_classes", 10)))
        if proposal_scores is None or proposal_scores.numel() == 0:
            score = meta.new_ones((meta.shape[0],))
        else:
            score = proposal_scores.view(-1).to(meta.device).float()
        return torch.stack([cx, cy, w, h, area, aspect, cls, score], dim=1)

    def visibility_gate_prior(self, visibility_logits: torch.Tensor, use_lidar: bool) -> torch.Tensor:
        if visibility_logits.numel() == 0:
            return visibility_logits.new_zeros((0, 3))

        vis_probs = torch.softmax(visibility_logits, dim=1)
        vis_levels = visibility_levels(
            self.visibility_bins,
            device=visibility_logits.device,
            dtype=visibility_logits.dtype,
        )
        vis_score = (vis_probs * vis_levels.unsqueeze(0)).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        return visibility_scores_to_prior(vis_score, use_lidar=use_lidar)

    def multimodal_forward(
        self,
        feat: torch.Tensor,
        proposals: torch.Tensor,
        proposal_scores: torch.Tensor | None = None,
        lidar_stats: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        use_lidar: bool = True,
        use_temporal: bool | None = None,
        disable_gate: bool = False,
    ) -> dict[str, torch.Tensor]:
        z_img, meta = self.roi_features(
            feat,
            proposals,
            out_size=int(self.cfg.get("roi_align", {}).get("out_size", 7)),
        )
        if meta.shape[0] == 0:
            empty = feat.new_zeros((0, self.fusion_dim))
            return {
                "img_features": z_img,
                "meta": meta,
                "lidar_features": empty,
                "geo_features": empty,
                "visibility_logits": feat.new_zeros((0, self.visibility_bins)),
                "visibility_prior": feat.new_zeros((0, 3)),
                "fusion_gate": feat.new_zeros((0, 3)),
                "fused_features": empty,
                "refined_features": empty,
                "score_logits": feat.new_zeros((0,)),
                "survival_logits": feat.new_zeros((0,)),
                "box_deltas": feat.new_zeros((0, 4)),
                "next_box_deltas": feat.new_zeros((0, 4)),
            }

        geo = self.proposal_geo_features(meta, proposal_scores=proposal_scores)
        geo_feat = self.geo_encoder(geo)
        if (not use_lidar) or lidar_stats is None or lidar_stats.numel() == 0:
            lidar_stats = meta.new_zeros((meta.shape[0], LIDAR_FEATURE_DIM))
        lidar_feat = self.lidar_encoder(lidar_stats.float())

        if z_img.shape[1] != self.fusion_dim:
            self._ensure_img_fusion_proj(z_img.shape[1], z_img.device)
            img_feat = self.img_fusion_proj(z_img)
        else:
            img_feat = z_img

        fusion_in = torch.cat([img_feat, lidar_feat, geo_feat], dim=1)
        visibility_logits = self.visibility_head(fusion_in)
        if disable_gate:
            fusion_gate = torch.full((meta.shape[0], 3), 1.0 / 3.0, device=meta.device, dtype=img_feat.dtype)
            visibility_prior = torch.full((meta.shape[0], 3), 1.0 / 3.0, device=meta.device, dtype=img_feat.dtype)
        else:
            base_gate = torch.softmax(self.fusion_gate(fusion_in), dim=1)
            visibility_prior = self.visibility_gate_prior(visibility_logits, use_lidar=use_lidar)
            fusion_gate = torch.lerp(base_gate, visibility_prior, self.visibility_gate_alpha)
            fusion_gate = fusion_gate / fusion_gate.sum(dim=1, keepdim=True).clamp(min=1e-6)

        fused = self.fusion_norm(
            fusion_gate[:, 0:1] * img_feat
            + fusion_gate[:, 1:2] * lidar_feat
            + fusion_gate[:, 2:3] * geo_feat
        )
        temporal_enabled = self.temporal_memory.enabled if use_temporal is None else bool(use_temporal)
        refined = self.temporal_memory(fused, history=history, history_mask=history_mask) if temporal_enabled else fused

        return {
            "img_features": z_img,
            "meta": meta,
            "lidar_features": lidar_feat,
            "geo_features": geo_feat,
            "visibility_logits": visibility_logits,
            "visibility_prior": visibility_prior,
            "fusion_gate": fusion_gate,
            "fused_features": fused,
            "refined_features": refined,
            "score_logits": self.score_head(refined).squeeze(1),
            "survival_logits": self.survival_head(refined).squeeze(1),
            "box_deltas": self.box_head(refined),
            "next_box_deltas": self.next_box_head(refined),
        }

    def id_logits(self, emb: torch.Tensor) -> torch.Tensor | None:
        if emb.numel() == 0:
            return None
        num_ids = int(self.cfg.get("id_classification", {}).get("num_ids", 0))
        if num_ids <= 0:
            return None
        self._ensure_id_head(emb.shape[1], emb.device)
        return self.id_head(emb)
