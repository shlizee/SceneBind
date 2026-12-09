#!/usr/bin/env python3
"""Build model for different training modes. Supports loading pretrained sub-model weights.

Modes:
  joint       — build full JointAVTModel (audio + visual + optional text)
  audio_only  — build SpatialAudioDETR standalone
  visual_only — build SpatialVisualDETR standalone
  text_only   — build SpatialTextClauseDETR standalone

When mode=joint, can optionally load pretrained weights for each sub-model
from previous single-modality training runs via --audio_ckpt, --visual_ckpt, --text_ckpt.
"""

from pathlib import Path

import torch

from .audio_detr import SpatialAudioDETR
from .freeze import freeze_scratch_setup
from .joint_avt import JointAVTModel
from .text_detr import SpatialTextClauseDETR
from .visual_detr import SpatialVisualDETR

# Unified spatial class counts — used everywhere
NUM_AZI = 14
NUM_ELEV = 5
NUM_DIST = 4


def _load_submodel_weights(model, ckpt_path, model_name, rank=0):
    """Load pretrained weights into a sub-model, ignoring mismatched head sizes."""
    if ckpt_path is None or not Path(ckpt_path).exists():
        return
    if rank == 0:
        print(f"  Loading pretrained {model_name} from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    msg = model.load_state_dict(sd, strict=False)
    if rank == 0:
        print(
            f"    missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}"
        )


def build_model(args, device, rank=0):
    """Build model based on args.mode. Returns (model, is_joint).

    Required args attributes:
        mode: "joint" | "audio_only" | "visual_only" | "text_only"
        n_slots, n_sem_layers, n_spa_layers
        m2d_ckpt, m2d_module_path, alignment_ckpt (for audio modes)
        audio_ckpt, visual_ckpt, text_ckpt (optional, for loading pretrained)
    """
    is_main = rank == 0
    mode = getattr(args, "mode", "joint")
    audio_aligned_dim = getattr(args, "audio_aligned_dim", 1152)
    audio_output_aligned_dim = getattr(args, "audio_output_aligned_dim", 1152)
    alignment_position = getattr(args, "alignment_position", "before")

    # --- Audio-only mode ---
    if mode == "audio_only":
        if is_main:
            print("Building SpatialAudioDETR (audio_only mode)...")
        model = SpatialAudioDETR(
            n_slots=args.n_slots,
            aligned_dim=audio_aligned_dim,
            output_aligned_dim=audio_output_aligned_dim,
            alignment_position=alignment_position,
            audio_proj_num_blocks=args.audio_proj_num_blocks,
            freeze_m2d=True,
            freeze_alignment=args.freeze_alignment,
            n_sem_decoder_layers=args.n_sem_layers,
            n_spa_decoder_layers=args.n_spa_layers,
            m2d_ckpt=args.m2d_ckpt,
            alignment_ckpt=args.alignment_ckpt,
            m2d_module_path=args.m2d_module_path,
            num_azimuth=NUM_AZI,
            num_elevation=NUM_ELEV,
            num_distance=NUM_DIST,
        ).to(device)
        _load_submodel_weights(model, getattr(args, "audio_ckpt", None), "audio", rank)
        return model, False

    # --- Visual-only mode ---
    if mode == "visual_only":
        if is_main:
            print("Building SpatialVisualDETR (visual_only mode)...")
        model = SpatialVisualDETR(
            n_slots=args.n_slots,
            aligned_dim=1152,
            n_sem_decoder_layers=args.n_sem_layers,
            n_spa_decoder_layers=args.n_spa_layers,
            num_azimuth=NUM_AZI,
            num_elevation=NUM_ELEV,
            num_distance=NUM_DIST,
        ).to(device)
        _load_submodel_weights(
            model, getattr(args, "visual_ckpt", None), "visual", rank
        )
        return model, False

    # --- Text-only mode ---
    if mode == "text_only":
        if is_main:
            print("Building SpatialTextClauseDETR (text_only mode)...")
        model = SpatialTextClauseDETR(
            n_slots=args.n_slots,
            aligned_dim=1152,
            num_azimuth=NUM_AZI,
            num_elevation=NUM_ELEV,
            num_distance=NUM_DIST,
        ).to(device)
        _load_submodel_weights(model, getattr(args, "text_ckpt", None), "text", rank)
        return model, False

    # --- Joint mode (default) ---
    if is_main:
        print("Building JointAVTModel (joint mode)...")

    audio_model = SpatialAudioDETR(
        n_slots=args.n_slots,
        aligned_dim=audio_aligned_dim,
        output_aligned_dim=audio_output_aligned_dim,
        alignment_position=alignment_position,
        audio_proj_num_blocks=args.audio_proj_num_blocks,
        freeze_m2d=True,
        freeze_alignment=args.freeze_alignment,
        n_sem_decoder_layers=args.n_sem_layers,
        n_spa_decoder_layers=args.n_spa_layers,
        m2d_ckpt=args.m2d_ckpt,
        alignment_ckpt=args.alignment_ckpt,
        m2d_module_path=args.m2d_module_path,
        num_azimuth=NUM_AZI,
        num_elevation=NUM_ELEV,
        num_distance=NUM_DIST,
    ).to(device)
    _load_submodel_weights(
        audio_model, getattr(args, "audio_ckpt", None), "audio", rank
    )

    visual_model = SpatialVisualDETR(
        n_slots=args.n_slots,
        aligned_dim=1152,
        n_sem_decoder_layers=args.n_sem_layers,
        n_spa_decoder_layers=args.n_spa_layers,
        num_azimuth=NUM_AZI,
        num_elevation=NUM_ELEV,
        num_distance=NUM_DIST,
    ).to(device)
    _load_submodel_weights(
        visual_model, getattr(args, "visual_ckpt", None), "visual", rank
    )

    text_model = None
    if args.use_text:
        text_model = SpatialTextClauseDETR(
            n_slots=args.n_slots,
            aligned_dim=1152,
            num_azimuth=NUM_AZI,
            num_elevation=NUM_ELEV,
            num_distance=NUM_DIST,
        ).to(device)
        _load_submodel_weights(
            text_model, getattr(args, "text_ckpt", None), "text", rank
        )

    model = JointAVTModel(
        audio_model,
        visual_model,
        text_model,
        aligned_dim=1152,
        spatial_emb_dim=256,
        num_azi=NUM_AZI,
        num_elev=NUM_ELEV,
        num_dist=NUM_DIST,
        use_text_adapter=getattr(args, "use_text_adapter", False),
    ).to(device)

    freeze_scratch_setup(model, freeze_alignment=args.freeze_alignment)
    return model, True
