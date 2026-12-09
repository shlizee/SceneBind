#!/usr/bin/env python3
"""SpatialVisualDETR — two-stage visual DETR with SigLIP2 features.

Copied from scripts/single_module/visual_detr_pretrain.py (model class only).
"""

import torch.nn as nn

from .query_decoder import ModalityQueryDecoder

# Unified spatial bins — all modalities use 14 azi / 5 elev / 4 dist
NUM_ELEVATION_CLASSES = 5
NUM_DISTANCE_CLASSES = 4


class SpatialVisualDETR(nn.Module):
    """Two-stage visual DETR: semantic slots then spatial classification.

    Stage 1: ModalityQueryDecoder cross-attends to SigLIP2 visual patches [B, 256, 1152]
    Stage 2: Spatial decoder — semantic slots cross-attend back to visual patches
    """

    def __init__(
        self,
        n_slots=10,
        aligned_dim=1152,
        n_sem_decoder_layers=2,
        n_spa_decoder_layers=2,
        num_azimuth=14,
        num_elevation=NUM_ELEVATION_CLASSES,
        num_distance=NUM_DISTANCE_CLASSES,
    ):
        super().__init__()
        self.n_slots = n_slots
        self.aligned_dim = aligned_dim

        self.sem_decoder = ModalityQueryDecoder(
            n_slots=n_slots, aligned_dim=aligned_dim, num_layers=n_sem_decoder_layers
        )

        spa_layer = nn.TransformerDecoderLayer(
            d_model=aligned_dim,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.spatial_decoder = nn.TransformerDecoder(
            spa_layer, num_layers=n_spa_decoder_layers
        )
        self.spatial_norm = nn.LayerNorm(aligned_dim, eps=1e-6)

        spatial_emb_dim = 256
        self.azi_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.elev_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.dist_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.azi_head = nn.Linear(spatial_emb_dim, num_azimuth)
        self.elev_head = nn.Linear(spatial_emb_dim, num_elevation)
        self.dist_head = nn.Linear(spatial_emb_dim, num_distance)

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"\nSpatialVisualDETR: Total={total:,}, Trainable={trainable:,}, Slots={n_slots}"
        )

    def forward(self, vis_features, return_attention=False):
        sem_result = self.sem_decoder(vis_features, return_attention=return_attention)
        slot_emb = sem_result["semantic_emb"]

        spatial_decoded = self.spatial_decoder(slot_emb, vis_features)
        spatial_decoded = self.spatial_norm(spatial_decoded)

        azi_emb = self.azi_proj(spatial_decoded)
        elev_emb = self.elev_proj(spatial_decoded)
        dist_emb = self.dist_proj(spatial_decoded)

        sem_out = {
            "slot_emb": slot_emb,
            "confidence": sem_result["confidence"],
            "clip_emb": sem_result["clip_emb"],
        }
        if return_attention and "cross_attention" in sem_result:
            sem_out["cross_attention"] = sem_result["cross_attention"]

        spatial_out = {
            "azi_logits": self.azi_head(azi_emb),
            "elev_logits": self.elev_head(elev_emb),
            "dist_logits": self.dist_head(dist_emb),
        }
        return sem_out, spatial_out
