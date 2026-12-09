#!/usr/bin/env python3
"""SpatialTextClauseDETR — dual-head per-clause model: semantic projection + spatial.

Copied from scripts/single_module/text_detr_pretrain_scene_clause.py (model class only).
External pip dependency: open_clip.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from pathlib import Path

NUM_AZIMUTH_CLASSES = 14
NUM_ELEVATION_CLASSES = 5
NUM_DISTANCE_CLASSES = 4


def _local_siglip2_tokenizer_source(siglip2_model: str) -> str:
    cache_root = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HOME")
    if cache_root:
        snapshot_root = (
            Path(cache_root)
            / "models--timm--ViT-SO400M-16-SigLIP2-256"
            / "snapshots"
        )
        snapshot_dirs = sorted(path for path in snapshot_root.glob("*") if path.is_dir())
        for snapshot_dir in snapshot_dirs:
            if (snapshot_dir / "tokenizer.json").exists():
                return f"local-dir:{snapshot_dir}"
    return siglip2_model


def _build_siglip2_tokenizer(siglip2_model: str, *, context_length: int | None = None):
    import open_clip
    from open_clip.tokenizer import HFTokenizer

    tokenizer_source = _local_siglip2_tokenizer_source(siglip2_model)
    if tokenizer_source.startswith("local-dir:"):
        return HFTokenizer(
            tokenizer_source.split("local-dir:", 1)[1],
            context_length=context_length,
        )
    return open_clip.get_tokenizer(siglip2_model)


class SpatialTextClauseDETR(nn.Module):
    """Dual-head per-clause model: semantic projection + spatial classification.

    No DETR decoder needed. Each clause is processed independently:
        clause → SigLIP2 → pooled [1152]
        → Sem head:     MLP → sem_emb [1152] → aligned with target
        → Spatial head:  MLP → azi/elev/dist classification
    """

    def __init__(
        self,
        n_slots=10,
        aligned_dim=1152,
        num_azimuth=NUM_AZIMUTH_CLASSES,
        num_elevation=NUM_ELEVATION_CLASSES,
        num_distance=NUM_DISTANCE_CLASSES,
        siglip2_model="ViT-SO400M-16-SigLIP2-256",
        siglip2_pretrained="webli",
    ):
        super().__init__()
        self.n_slots = n_slots
        self.aligned_dim = aligned_dim

        # --- Frozen SigLIP2 text encoder ---
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(
            siglip2_model, pretrained=siglip2_pretrained
        )
        self.text_model = model.text
        self.text_projection = (
            model.text_projection if hasattr(model, "text_projection") else None
        )
        text_context_length = None
        if hasattr(model, "context_length"):
            text_context_length = int(model.context_length)
        elif hasattr(self.text_model, "context_length"):
            text_context_length = int(self.text_model.context_length)
        elif hasattr(self.text_model, "positional_embedding"):
            text_context_length = int(self.text_model.positional_embedding.shape[0])
        self.tokenizer = _build_siglip2_tokenizer(
            siglip2_model,
            context_length=text_context_length,
        )
        for p in self.text_model.parameters():
            p.requires_grad = False
        self.text_model.eval()
        if self.text_projection is not None:
            for p in self.text_projection.parameters():
                p.requires_grad = False
        del model

        # --- Semantic projection head ---
        self.sem_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, aligned_dim),
            nn.GELU(),
            nn.Linear(aligned_dim, aligned_dim),
        )

        # --- Spatial classification heads ---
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
            f"\nSpatialTextClauseDETR: Total={total:,}, Trainable={trainable:,}, Slots={n_slots}"
        )

    @torch.no_grad()
    def encode_text_pooled(self, texts, device):
        tokens = self.tokenizer(texts).to(device)
        text_out = self.text_model(tokens)
        text_emb = (
            text_out[:, -1]
            if hasattr(text_out, "shape") and len(text_out.shape) == 3
            else text_out
        )
        if self.text_projection is not None:
            text_emb = self.text_projection(text_emb)
        return F.normalize(text_emb.float(), dim=-1)

    @torch.no_grad()
    def encode_clauses(self, clause_texts_batch, source_mask, device):
        B = len(clause_texts_batch)
        max_slots = source_mask.shape[1]
        flat_texts, flat_indices = [], []
        for b in range(B):
            for s in range(min(len(clause_texts_batch[b]), max_slots)):
                if source_mask[b, s]:
                    flat_texts.append(clause_texts_batch[b][s])
                    flat_indices.append((b, s))

        context = torch.zeros(B, max_slots, self.aligned_dim, device=device)
        if not flat_texts:
            return context

        all_embs = []
        for i in range(0, len(flat_texts), 256):
            batch = flat_texts[i : i + 256]
            with torch.cuda.amp.autocast(dtype=torch.float16):
                embs = self.encode_text_pooled(batch, device)
            all_embs.append(embs)
        flat_embs = torch.cat(all_embs, dim=0)

        for i, (b, s) in enumerate(flat_indices):
            context[b, s] = flat_embs[i]
        return context

    @torch.no_grad()
    def encode_targets(self, target_texts, source_mask, device):
        return self.encode_clauses(target_texts, source_mask, device)

    def forward_semantic(self, clause_texts, source_mask, device=None):
        """Encode clauses + semantic projection only (no spatial heads).

        Used by JointAVTModel so that shared spatial heads are applied instead.
        """
        if device is None:
            device = next(self.sem_proj.parameters()).device
        clause_embs = self.encode_clauses(clause_texts, source_mask, device)
        sem_emb = F.normalize(self.sem_proj(clause_embs), dim=-1)
        return {
            "slot_emb": clause_embs,
            "sem_emb": sem_emb,
            "clause_embs": clause_embs,
        }

    def forward(self, clause_texts, source_mask, device=None):
        if device is None:
            device = next(self.sem_proj.parameters()).device
        clause_embs = self.encode_clauses(clause_texts, source_mask, device)
        sem_emb = F.normalize(self.sem_proj(clause_embs), dim=-1)
        azi_emb = self.azi_proj(clause_embs)
        elev_emb = self.elev_proj(clause_embs)
        dist_emb = self.dist_proj(clause_embs)
        return {
            "slot_emb": clause_embs,
            "sem_emb": sem_emb,
            "azi_logits": self.azi_head(azi_emb),
            "elev_logits": self.elev_head(elev_emb),
            "dist_logits": self.dist_head(dist_emb),
            "azi_emb": azi_emb,
            "elev_emb": elev_emb,
            "dist_emb": dist_emb,
        }
