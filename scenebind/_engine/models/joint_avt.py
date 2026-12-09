#!/usr/bin/env python3
"""JointAVTModel — wraps audio, visual, and text sub-models with shared spatial heads."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_normalize(x, dim=-1):
    x = x.float()
    n = x.norm(dim=dim, keepdim=True).clamp(min=1e-8)
    return x / n


class CachedTextAdapter(nn.Module):
    """Small residual MLP that gently adapts cached SigLIP2 text features."""

    def __init__(self, dim=1152, hidden_dim=1152, residual_scale=0.1):
        super().__init__()
        self.residual_scale = residual_scale
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        base = _safe_normalize(x)
        delta = self.fc2(F.gelu(self.fc1(self.norm(base))))
        return _safe_normalize(base + self.residual_scale * delta)


class JointAVTModel(nn.Module):
    """Wraps audio, visual, and text models with shared spatial heads.

    Frozen: M2D backbone, audio_proj, clip_adapter, SigLIP2 text encoder.
    Trainable: SELDNet, sem_decoders, spatial_decoders, text heads, shared spatial proj+heads.
    """

    def __init__(
        self,
        audio_model,
        visual_model,
        text_model=None,
        aligned_dim=1152,
        spatial_emb_dim=256,
        num_azi=14,
        num_elev=5,
        num_dist=4,
        use_text_adapter=False,
        text_adapter_warmup_epochs=3,
        text_adapter_preserve_weight=0.02,
    ):
        super().__init__()
        self.audio_model = audio_model
        self.visual_model = visual_model
        self.text_model = text_model
        self.aligned_dim = aligned_dim
        self.n_slots = audio_model.n_slots
        self.text_adapter = (
            CachedTextAdapter(dim=aligned_dim, hidden_dim=aligned_dim)
            if use_text_adapter
            else None
        )
        self.text_adapter_warmup_epochs = text_adapter_warmup_epochs
        self.text_adapter_preserve_weight = text_adapter_preserve_weight

        # Per-modal spatial projections
        self.audio_azi_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.audio_elev_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.audio_dist_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.visual_azi_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.visual_elev_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.visual_dist_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.text_azi_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.text_elev_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )
        self.text_dist_proj = nn.Sequential(
            nn.LayerNorm(aligned_dim),
            nn.Linear(aligned_dim, spatial_emb_dim),
            nn.GELU(),
        )

        # Shared classification heads (unified across modalities)
        self.shared_azi_head = nn.Linear(spatial_emb_dim, num_azi)
        self.shared_elev_head = nn.Linear(spatial_emb_dim, num_elev)
        self.shared_dist_head = nn.Linear(spatial_emb_dim, num_dist)

    def _apply_proj_and_heads(self, spatial_features, modality):
        if modality == "audio":
            projs = (self.audio_azi_proj, self.audio_elev_proj, self.audio_dist_proj)
        elif modality == "text":
            projs = (self.text_azi_proj, self.text_elev_proj, self.text_dist_proj)
        else:
            projs = (self.visual_azi_proj, self.visual_elev_proj, self.visual_dist_proj)
        azi_emb = projs[0](spatial_features)
        elev_emb = projs[1](spatial_features)
        dist_emb = projs[2](spatial_features)
        return {
            "azi_emb": azi_emb,
            "elev_emb": elev_emb,
            "dist_emb": dist_emb,
            "azi_logits": self.shared_azi_head(azi_emb),
            "elev_logits": self.shared_elev_head(elev_emb),
            "dist_logits": self.shared_dist_head(dist_emb),
            "spatial_features": spatial_features,
        }

    # ------------------------------------------------------------------
    # Audio paths
    # ------------------------------------------------------------------

    def forward_audio(self, audio_wav, source_sr=32000):
        """Full audio forward: M2D + SELDNet → sem + shared spatial heads."""
        am = self.audio_model
        mono_16k, binaural_16k = am._prepare_audio(audio_wav, source_sr=source_sr)
        m2d_ctx = am._extract_m2d_patches(mono_16k)
        sem_out = am.sem_decoder(m2d_ctx)
        seld_ctx = am._extract_seldnet_patches(binaural_16k)
        T_m, T_s = m2d_ctx.shape[1], seld_ctx.shape[1]
        if T_m != T_s:
            seld_ctx = F.interpolate(
                seld_ctx.permute(0, 2, 1),
                size=T_m,
                mode="linear",
                align_corners=False,
            ).permute(0, 2, 1)
        combined = m2d_ctx + seld_ctx
        spatial_decoded = am.spatial_decoder(sem_out["semantic_emb"], combined)
        spatial_features = am.spatial_norm(spatial_decoded)
        sem_result = {
            "clip_emb": sem_out["clip_emb"],
            "slot_emb": sem_out["semantic_emb"],
            "confidence": sem_out["confidence"],
        }
        return sem_result, self._apply_proj_and_heads(spatial_features, "audio")

    def forward_audio_semantic_only(self, audio_wav, source_sr=16000):
        """Semantic-only forward for AudioCaps (no spatial branch)."""
        out = self.audio_model.forward_semantic_only(audio_wav, source_sr=source_sr)
        return {
            "clip_emb": out["clip_emb"],
            "slot_emb": out["slot_emb"],
            "confidence": out["confidence"],
        }

    def forward_audio_full(self, audio_wav, source_sr=32000):
        """Full forward via sub-model heads (for RIR validation)."""
        sem_out, spa_out = self.audio_model.forward_full(audio_wav, source_sr=source_sr)
        return (
            {
                "clip_emb": sem_out["clip_emb"],
                "slot_emb": sem_out["slot_emb"],
                "confidence": sem_out["confidence"],
            },
            spa_out,
        )

    # ------------------------------------------------------------------
    # Visual path
    # ------------------------------------------------------------------

    def forward_visual(self, vis_features, *, return_attention=False):
        """Visual forward: SigLIP2 patches → sem + shared spatial heads."""
        vm = self.visual_model
        sem_out = vm.sem_decoder(vis_features, return_attention=return_attention)
        slot_emb = sem_out["semantic_emb"]
        spatial_decoded = vm.spatial_decoder(slot_emb, vis_features)
        spatial_features = vm.spatial_norm(spatial_decoded)
        sem_result = {
            "clip_emb": sem_out["clip_emb"],
            "slot_emb": sem_out["semantic_emb"],
            "confidence": sem_out["confidence"],
        }
        if return_attention:
            sem_result["global_cross_attention"] = sem_out["global_cross_attention"]
            sem_result["cross_attention"] = sem_out["cross_attention"]
        return sem_result, self._apply_proj_and_heads(spatial_features, "visual")

    # ------------------------------------------------------------------
    # Text path
    # ------------------------------------------------------------------

    def forward_text(self, clause_texts, source_mask, device=None):
        if self.text_model is None:
            return None
        sem_out = self.text_model.forward_semantic(
            clause_texts, source_mask, device=device
        )
        spatial = self._apply_proj_and_heads(sem_out["clause_embs"], "text")
        sem_out.update(spatial)
        return sem_out

    # ------------------------------------------------------------------
    # Joint A+V forward
    # ------------------------------------------------------------------

    def forward(self, audio_wav, vis_features, source_sr=32000):
        sem_a, spa_a = self.forward_audio(audio_wav, source_sr=source_sr)
        sem_v, spa_v = self.forward_visual(vis_features)
        return sem_a, spa_a, sem_v, spa_v

    def adapt_text_features(self, x, valid_mask=None, epoch=0):
        """Adapt cached text embeddings conservatively and return preserve penalty."""
        zero = x.new_tensor(0.0)
        if self.text_adapter is None:
            return x, zero

        adapted = self.text_adapter(x)
        base = _safe_normalize(x)

        if epoch < self.text_adapter_warmup_epochs:
            # Keep the adapter in the autograd graph during warmup so DDP sees a
            # consistent set of used parameters across epochs, but preserve the
            # exact pre-adapter features until warmup ends.
            return x + adapted.sum() * 0.0, zero

        if valid_mask is not None:
            mask = valid_mask
            while mask.dim() < adapted.dim():
                mask = mask.unsqueeze(-1)
            adapted = torch.where(mask, adapted, torch.zeros_like(adapted))
            preserve = 1.0 - (adapted * base).sum(dim=-1)
            preserve = preserve[valid_mask]
        else:
            preserve = 1.0 - (adapted * base).sum(dim=-1)

        if preserve.numel() == 0:
            return adapted, zero
        return adapted, self.text_adapter_preserve_weight * preserve.mean()
