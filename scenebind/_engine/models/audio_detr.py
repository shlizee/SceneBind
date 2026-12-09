#!/usr/bin/env python3
"""SpatialAudioDETR — two-stage DETR for joint semantic + spatial audio understanding.

Copied from libs/models/spatial_audio_detr.py.
External runtime dependency: M2D checkpoint (path passed via constructor args).
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from .binaural_frontend import BinauralFrontend
from .query_decoder import ModalityQueryDecoder, forward_decoder_with_attention_hooks


# ==================== M2D Alignment ====================


class DeepResidualMLPAlignment(nn.Module):
    """Deep MLP with residual connections for M2D (768) → SigLIP (1152) alignment."""

    def __init__(
        self, in_dim=768, out_dim=1152, hidden_dim=1024, num_blocks=5, dropout=0.1
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        self.blocks = nn.ModuleList()
        self.scales = nn.ParameterList()
        for _ in range(num_blocks):
            block = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(dropout),
            )
            self.blocks.append(block)
            self.scales.append(nn.Parameter(torch.ones(1) * 0.1))
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        x = self.input_proj(x)
        for block, scale in zip(self.blocks, self.scales):
            x = x + scale * block(x)
        return self.output_head(x)


# ==================== SpatialAudioDETR ====================

# Unified spatial bins — all modalities use 14 azi / 5 elev / 4 dist
NUM_AZIMUTH_CLASSES = 14
NUM_ELEVATION_CLASSES = 5
NUM_DISTANCE_CLASSES = 4


class SpatialAudioDETR(nn.Module):
    """Two-stage DETR: semantic identification then spatial localization.

    Args:
        m2d_ckpt: Path to M2D pretrained checkpoint (REQUIRED).
        alignment_ckpt: Path to M2D→SigLIP alignment checkpoint (optional).
        m2d_module_path: Path to directory containing portable_m2d.py (REQUIRED).
    """

    def __init__(
        self,
        n_slots=10,
        aligned_dim=1152,
        m2d_dim=768,
        output_aligned_dim=1152,
        alignment_position="before",
        audio_proj_num_blocks=5,
        seld_cnn_dim=64,
        n_sem_decoder_layers=2,
        n_spa_decoder_layers=2,
        freeze_m2d=True,
        freeze_alignment=False,
        freeze_seldnet=False,
        m2d_ckpt=None,
        alignment_ckpt=None,
        m2d_module_path=None,
        num_azimuth=NUM_AZIMUTH_CLASSES,
        num_elevation=NUM_ELEVATION_CLASSES,
        num_distance=NUM_DISTANCE_CLASSES,
    ):
        super().__init__()
        self.n_slots = n_slots
        self.aligned_dim = aligned_dim
        self.output_aligned_dim = output_aligned_dim
        self.alignment_position = alignment_position
        self.freeze_m2d = freeze_m2d

        # --- M2D backbone (pretrained, frozen) ---
        assert m2d_ckpt is not None, "m2d_ckpt path is required"
        assert m2d_module_path is not None, "m2d_module_path is required"
        sys.path.insert(0, m2d_module_path)
        from portable_m2d import PortableM2D

        self.m2d = PortableM2D(m2d_ckpt, flat_features=True)
        if freeze_m2d:
            for p in self.m2d.parameters():
                p.requires_grad = False

        # Alignment module can live either before DETR (default) or after DETR.
        # before: M2D 768 -> DETR dim
        # after:  DETR-native dim -> output_aligned_dim (e.g. SigLIP 1152)
        if alignment_position == "before":
            proj_in_dim = m2d_dim
            proj_out_dim = aligned_dim
        elif alignment_position == "after":
            proj_in_dim = aligned_dim
            proj_out_dim = output_aligned_dim
        else:
            raise ValueError(
                f"Unsupported alignment_position={alignment_position!r}; "
                "expected 'before' or 'after'"
            )

        self.audio_proj = DeepResidualMLPAlignment(
            in_dim=proj_in_dim,
            out_dim=proj_out_dim,
            hidden_dim=1024,
            num_blocks=audio_proj_num_blocks,
        )
        if alignment_ckpt and Path(alignment_ckpt).exists():
            print(f"Loading M2D alignment from {alignment_ckpt}")
            self.audio_proj.load_state_dict(
                torch.load(alignment_ckpt, map_location="cpu")
            )
        if freeze_alignment:
            for p in self.audio_proj.parameters():
                p.requires_grad = False

        # SceneBind release change: use only the paper's binaural CNN features.
        self.seldnet = BinauralFrontend(n_fft=1024, hop_length=512, channels=seld_cnn_dim)
        if freeze_seldnet:
            for p in self.seldnet.parameters():
                p.requires_grad = False

        self.seld_patch_proj = nn.Sequential(
            nn.Linear(seld_cnn_dim, aligned_dim), nn.LayerNorm(aligned_dim), nn.GELU()
        )

        # --- Stage 1: Semantic DETR ---
        self.sem_decoder = ModalityQueryDecoder(
            n_slots=n_slots, aligned_dim=aligned_dim, num_layers=n_sem_decoder_layers
        )

        # --- Stage 2: Spatial Decoder ---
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

        self._resamplers = {}
        self._print_params()

    def _print_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"\nSpatialAudioDETR: Total={total:,}, Trainable={trainable:,}, Slots={self.n_slots}"
        )

    def _extract_m2d_patches(self, mono_16k):
        if self.freeze_m2d:
            with torch.no_grad():
                self.m2d.eval()
                lms = self.m2d.to_normalized_feature(mono_16k)
                m2d_feat = self.m2d.encode_lms(lms)
        else:
            lms = self.m2d.to_normalized_feature(mono_16k)
            m2d_feat = self.m2d.encode_lms(lms)
        if self.alignment_position == "before":
            return self.audio_proj(m2d_feat)
        return m2d_feat

    def _extract_seldnet_patches(self, binaural_16k):
        spatial_patches = self.seldnet(binaural_16k)
        patches = spatial_patches.permute(0, 2, 1, 3).mean(dim=-1)
        return self.seld_patch_proj(patches)

    def _prepare_audio(self, audio_wav, source_sr=32000):
        if audio_wav.shape[1] == 1:
            audio_wav = audio_wav.repeat(1, 2, 1)
        mono = (audio_wav[:, 0] + audio_wav[:, 1]) / 2
        if source_sr != 16000:
            if source_sr not in self._resamplers:
                self._resamplers[source_sr] = torchaudio.transforms.Resample(
                    source_sr, 16000
                )
            resampler = self._resamplers[source_sr].to(audio_wav.device)
            mono_16k = resampler(mono)
            binaural_16k = resampler(audio_wav)
        else:
            mono_16k = mono
            binaural_16k = audio_wav
        return mono_16k, binaural_16k

    def forward_semantic_only(self, audio_wav, source_sr=16000):
        mono_16k, _ = self._prepare_audio(audio_wav, source_sr=source_sr)
        m2d_ctx = self._extract_m2d_patches(mono_16k)
        return self.forward_semantic_from_m2d(m2d_ctx)

    def forward_semantic_from_m2d(self, m2d_ctx):
        sem_out = self.sem_decoder(m2d_ctx)
        if self.alignment_position == "after":
            clip_emb_aligned = self.audio_proj(sem_out["clip_emb"])
            slot_emb_aligned = self.audio_proj(sem_out["semantic_emb"])
        else:
            clip_emb_aligned = sem_out["clip_emb"]
            slot_emb_aligned = sem_out["semantic_emb"]
        return {
            "clip_emb": sem_out["clip_emb"],
            "slot_emb": sem_out["semantic_emb"],
            "confidence": sem_out["confidence"],
            "clip_emb_aligned": clip_emb_aligned,
            "slot_emb_aligned": slot_emb_aligned,
        }

    def forward(self, audio_wav, source_sr=32000, mode="full"):
        if mode == "semantic_only":
            return self.forward_semantic_only(audio_wav, source_sr=source_sr)
        return self.forward_full(audio_wav, source_sr=source_sr)

    def forward_full(self, audio_wav, source_sr=32000, return_attention=False):
        mono_16k, binaural_16k = self._prepare_audio(audio_wav, source_sr=source_sr)
        m2d_ctx = self._extract_m2d_patches(mono_16k)
        sem_out = self.sem_decoder(m2d_ctx, return_attention=return_attention)
        sem_slots = sem_out["semantic_emb"]

        seld_ctx = self._extract_seldnet_patches(binaural_16k)
        T_m, T_s = m2d_ctx.shape[1], seld_ctx.shape[1]
        if T_m != T_s:
            seld_ctx = F.interpolate(
                seld_ctx.permute(0, 2, 1), size=T_m, mode="linear", align_corners=False
            ).permute(0, 2, 1)
        combined_ctx = m2d_ctx + seld_ctx

        if return_attention:
            spatial_decoded, spatial_cross_attns = forward_decoder_with_attention_hooks(
                self.spatial_decoder,
                sem_slots,
                combined_ctx,
            )
        else:
            spatial_decoded = self.spatial_decoder(sem_slots, combined_ctx)
            spatial_cross_attns = None
        spatial_features = self.spatial_norm(spatial_decoded)

        azi_emb = self.azi_proj(spatial_features)
        elev_emb = self.elev_proj(spatial_features)
        dist_emb = self.dist_proj(spatial_features)

        sem_result = {
            "clip_emb": sem_out["clip_emb"],
            "slot_emb": sem_out["semantic_emb"],
            "confidence": sem_out["confidence"],
        }
        if self.alignment_position == "after":
            sem_result["clip_emb_aligned"] = self.audio_proj(sem_out["clip_emb"])
            sem_result["slot_emb_aligned"] = self.audio_proj(sem_out["semantic_emb"])
        else:
            sem_result["clip_emb_aligned"] = sem_out["clip_emb"]
            sem_result["slot_emb_aligned"] = sem_out["semantic_emb"]
        if return_attention and "cross_attention" in sem_out:
            sem_result["cross_attention"] = sem_out["cross_attention"]

        spatial_result = {
            "azi_emb": azi_emb,
            "elev_emb": elev_emb,
            "dist_emb": dist_emb,
            "azi_logits": self.azi_head(azi_emb),
            "elev_logits": self.elev_head(elev_emb),
            "dist_logits": self.dist_head(dist_emb),
            "spatial_features": spatial_features,
        }
        if return_attention and spatial_cross_attns is not None:
            spatial_result["cross_attention"] = spatial_cross_attns[-1]
            spatial_result["cross_attention_all_layers"] = spatial_cross_attns

        return sem_result, spatial_result
