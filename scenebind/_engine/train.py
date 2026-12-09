#!/usr/bin/env python3
"""
Joint AVT training — main entry point. Self-contained, no external project imports.

Modes:
  --mode joint       Train audio+visual+text together (default)
  --mode audio_only  Train audio DETR only (RIR + AudioCaps)
  --mode visual_only Train visual DETR only (data_2sample)
  --mode text_only   Train text clause model only (scene_1m)

All modalities use unified spatial bins: 14 azi / 5 elev / 4 dist.
When --mode joint, optionally load pretrained sub-model weights via
  --audio_ckpt, --visual_ckpt, --text_ckpt.
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import build_datasets, joint_collate_fn
from datasets.audiocaps_dataset import audiocaps_collate_fn
from datasets.av_dataset import crossmodal_collate_fn
from datasets.rir_dataset import rir_collate_fn
from datasets.text_dataset import clause_collate_fn
from datasets.visual_dataset import visual_collate_fn
from eval.format import format_val_log
from losses import JointLoss, hungarian_match_gt
from losses.joint_v2 import JointLossV2
from models import build_model
from utils import (
    cleanup_ddp,
    get_cosine_lr,
    is_main,
    Logger,
    save_config,
    set_seed,
    setup_ddp,
)
from validate import run_validation

VAL_COLLATE_MAP = {
    "av": crossmodal_collate_fn,
    "av_sphere": crossmodal_collate_fn,
    "rir": rir_collate_fn,
    "audiocaps": audiocaps_collate_fn,
    "visual": visual_collate_fn,
    "text": clause_collate_fn,
}

PROJECT_ROOT = Path(__file__).resolve().parent


def _slice_modal_outputs(modal_out, keep):
    return {k: v[keep] for k, v in modal_out.items()}


def _shift_probs_circular(probs, deltas):
    return torch.stack(
        [torch.roll(p, shifts=int(delta.item()), dims=-1) for p, delta in zip(probs, deltas)]
    )


def _shift_probs_clipped(probs, deltas):
    shifted = []
    n_bins = probs.shape[-1]
    for p, delta in zip(probs, deltas):
        out = torch.zeros_like(p)
        step = int(delta.item())
        for src_idx in range(n_bins):
            dst_idx = min(max(src_idx + step, 0), n_bins - 1)
            out[dst_idx] += p[src_idx]
        shifted.append(out)
    return torch.stack(shifted)


def _symmetric_shift_kl(anchor_logits, pair_logits, deltas, circular):
    if anchor_logits.shape[0] == 0:
        return anchor_logits.new_tensor(0.0)
    anchor_probs = F.softmax(anchor_logits.float(), dim=-1).detach()
    pair_probs = F.softmax(pair_logits.float(), dim=-1).detach()
    shifter = _shift_probs_circular if circular else _shift_probs_clipped
    target_pair = shifter(anchor_probs, deltas)
    target_anchor = shifter(pair_probs, -deltas)
    loss_pair = F.kl_div(
        F.log_softmax(pair_logits.float(), dim=-1), target_pair, reduction="batchmean"
    )
    loss_anchor = F.kl_div(
        F.log_softmax(anchor_logits.float(), dim=-1),
        target_anchor,
        reduction="batchmean",
    )
    return 0.5 * (loss_pair + loss_anchor)


def _sphere_pair_consistency_loss(
    sem_anchor,
    spa_anchor,
    sem_pair,
    spa_pair,
    text_embs,
    source_mask,
    pair_source_mask,
    azi_labels,
    elev_labels,
    pair_azi_labels,
    pair_elev_labels,
    delta_azi,
    delta_elev,
    sem_threshold=0.55,
):
    matched_anchor_azi = []
    matched_pair_azi = []
    matched_anchor_elev = []
    matched_pair_elev = []
    used_delta_azi = []
    used_delta_elev = []

    batch_size = sem_anchor["slot_emb"].shape[0]
    for b in range(batch_size):
        vi = source_mask[b].nonzero(as_tuple=True)[0]
        pvi = pair_source_mask[b].nonzero(as_tuple=True)[0]
        if len(vi) == 0 or len(pvi) == 0:
            continue

        target = text_embs[b, vi]
        anchor_si, anchor_ti = hungarian_match_gt(
            sem_anchor["slot_emb"][b],
            sem_anchor["confidence"][b],
            target,
            spa_anchor["azi_logits"][b],
            spa_anchor["elev_logits"][b],
            spa_anchor["dist_logits"][b],
            azi_labels[b, vi],
            elev_labels[b, vi],
            None,
        )
        pair_si, pair_ti = hungarian_match_gt(
            sem_pair["slot_emb"][b],
            sem_pair["confidence"][b],
            target,
            spa_pair["azi_logits"][b],
            spa_pair["elev_logits"][b],
            spa_pair["dist_logits"][b],
            pair_azi_labels[b, pvi],
            pair_elev_labels[b, pvi],
            None,
        )
        if len(anchor_si) == 0 or len(pair_si) == 0:
            continue

        anchor_slot = int(anchor_si[0].item())
        pair_slot = int(pair_si[0].item())
        anchor_gt = int(anchor_ti[0].item())
        pair_gt = int(pair_ti[0].item())
        anchor_sim = F.cosine_similarity(
            sem_anchor["slot_emb"][b, anchor_slot].float().unsqueeze(0),
            target[anchor_gt].float().unsqueeze(0),
        ).item()
        pair_sim = F.cosine_similarity(
            sem_pair["slot_emb"][b, pair_slot].float().unsqueeze(0),
            target[pair_gt].float().unsqueeze(0),
        ).item()
        if min(anchor_sim, pair_sim) < sem_threshold:
            continue

        matched_anchor_azi.append(spa_anchor["azi_logits"][b, anchor_slot])
        matched_pair_azi.append(spa_pair["azi_logits"][b, pair_slot])
        matched_anchor_elev.append(spa_anchor["elev_logits"][b, anchor_slot])
        matched_pair_elev.append(spa_pair["elev_logits"][b, pair_slot])
        used_delta_azi.append(delta_azi[b])
        used_delta_elev.append(delta_elev[b])

    if not matched_anchor_azi:
        zero = sem_anchor["slot_emb"].new_tensor(0.0)
        return zero, zero, 0

    anchor_azi = torch.stack(matched_anchor_azi)
    pair_azi = torch.stack(matched_pair_azi)
    anchor_elev = torch.stack(matched_anchor_elev)
    pair_elev = torch.stack(matched_pair_elev)
    delta_azi_t = torch.stack(used_delta_azi)
    delta_elev_t = torch.stack(used_delta_elev)
    loss_azi = _symmetric_shift_kl(anchor_azi, pair_azi, delta_azi_t, circular=True)
    loss_elev = _symmetric_shift_kl(
        anchor_elev, pair_elev, delta_elev_t, circular=False
    )
    return loss_azi, loss_elev, len(matched_anchor_azi)


def parse_args():
    p = argparse.ArgumentParser(description="Joint AVT Training")

    # Training mode
    p.add_argument(
        "--mode",
        type=str,
        default="joint",
        choices=["joint", "audio_only", "visual_only", "text_only"],
        help="joint: all modalities together; *_only: single modality",
    )

    # Pretrained sub-model checkpoints (for joint mode, load previous single-modality weights)
    p.add_argument(
        "--audio_ckpt",
        type=str,
        default=None,
        help="Pretrained audio DETR checkpoint (loaded into audio sub-model)",
    )
    p.add_argument(
        "--visual_ckpt",
        type=str,
        default=None,
        help="Pretrained visual DETR checkpoint (loaded into visual sub-model)",
    )
    p.add_argument(
        "--text_ckpt",
        type=str,
        default=None,
        help="Pretrained text DETR checkpoint (loaded into text sub-model)",
    )

    # Dataset weights (relative, for joint mode)
    p.add_argument("--w_ds_av", type=float, default=1.0)
    p.add_argument(
        "--w_ds_sphere_av",
        type=float,
        default=0.0,
        help="Optional separate weight for sphere360 AV samples.",
    )
    p.add_argument("--w_ds_audio", type=float, default=0.6)
    p.add_argument("--w_ds_visual", type=float, default=0.5)
    p.add_argument(
        "--sampling_alpha",
        type=float,
        default=0.5,
        help="Temperature for dataset size rebalancing: p_i ∝ n_i^α × w_i. "
        "α=1.0: proportional to size, α=0.5: sqrt rebalancing (default), "
        "α=0.0: ignore size",
    )
    p.add_argument("--w_ds_text", type=float, default=0.0)

    # Data paths (no hardcoded defaults — pass via CLI or shell script)
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument(
        "--data_json_dir",
        type=str,
        default=None,
        help="Optional dir containing {split}.json or {split}_dedup.json overrides for --data_dir.",
    )
    p.add_argument(
        "--data_feat_dir",
        type=str,
        default=None,
        help="Optional feature dir for --data_dir when cached features live outside the dataset folder.",
    )
    p.add_argument("--sphere360_dir", type=str, default=None)
    p.add_argument("--sphere360_feat_dir", type=str, default=None)
    p.add_argument("--rir_dir", type=str, default=None)
    p.add_argument("--vggsound_dir", type=str, default=None)
    p.add_argument("--audiocaps_dir", type=str, default=None)
    p.add_argument("--scene_dir", type=str, default=None)
    p.add_argument(
        "--coco_dir",
        type=str,
        default=None,
        help="MSCOCO data dir. Adds COCO to visual training data.",
    )
    p.add_argument(
        "--coco_unique_tags",
        action="store_true",
        help="Drop COCO samples that contain repeated semantic tags. "
        "Disabled by default so clip-level contrastive can use the full COCO set.",
    )

    # M2D backbone paths
    p.add_argument(
        "--m2d_ckpt",
        type=str,
        default=str(
            PROJECT_ROOT
            / "thirdparty/m2d/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth"
        ),
    )
    p.add_argument(
        "--m2d_module_path",
        type=str,
        default=str(PROJECT_ROOT / "thirdparty/m2d/examples"),
    )
    p.add_argument(
        "--alignment_ckpt",
        type=str,
        default=str(PROJECT_ROOT / ".checkpoints/m2d_alignment_poc/best_alignment.pt"),
    )
    p.add_argument(
        "--freeze_alignment",
        dest="freeze_alignment",
        action="store_true",
        help="Freeze the pretrained M2D->SigLIP alignment module during training.",
    )
    p.add_argument(
        "--unfreeze_alignment",
        dest="freeze_alignment",
        action="store_false",
        help="Allow the pretrained M2D->SigLIP alignment module to finetune during training.",
    )
    p.set_defaults(freeze_alignment=True)
    p.add_argument(
        "--alignment_lr_mult",
        type=float,
        default=1.0,
        help="Learning-rate multiplier for audio_proj when it is trainable.",
    )
    p.add_argument(
        "--audio_proj_num_blocks",
        type=int,
        default=5,
        help="Number of residual MLP blocks in the M2D->SigLIP audio alignment module.",
    )

    # Model
    p.add_argument("--n_slots", type=int, default=50)
    p.add_argument(
        "--max_gt_slots",
        type=int,
        default=None,
        help=(
            "Optional cap on GT events/clauses carried per sample. By default the "
            "dataset uses its real maximum GT count, so rectangular Hungarian "
            "matching chooses the best min(num_gt, n_slots) pairs."
        ),
    )
    p.add_argument("--n_sem_layers", type=int, default=1)
    p.add_argument("--n_spa_layers", type=int, default=1)

    # Training
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument(
        "--flipaug",
        type=int,
        choices=[0, 1],
        default=1,
        help="Enable binaural train-time left/right flip augmentation (1=on, 0=off).",
    )
    p.add_argument(
        "--val_batch_size",
        type=int,
        default=None,
        help="Validation batch size (default: batch_size // 2)",
    )
    p.add_argument(
        "--val_num_workers",
        type=int,
        default=1,
        help="Validation dataloader workers. Keep small to avoid host OOM.",
    )
    p.add_argument("--save_dir", type=str, default=".checkpoints/joint_avt")

    # Loss weights (set 0 to disable)
    p.add_argument("--w_sem", type=float, default=1.0, help="Semantic alignment weight")
    p.add_argument(
        "--w_audiocaps_sem",
        type=float,
        default=None,
        help="Override AudioCaps slot/event semantic cosine weight. Defaults to --w_sem.",
    )
    p.add_argument(
        "--w_coco_sem",
        type=float,
        default=None,
        help="Override COCO visual slot semantic cosine weight. Defaults to --w_sem.",
    )
    p.add_argument("--w_conf", type=float, default=2.0, help="Confidence BCE weight")
    p.add_argument(
        "--w_spatial",
        type=float,
        default=1.0,
        help="Spatial CE weight (azi=1x, elev=0.5x, dist=0.5x)",
    )
    p.add_argument(
        "--w_text_sem", type=float, default=0.0, help="Text semantic projection weight"
    )
    p.add_argument(
        "--w_text_spa", type=float, default=0.0, help="Text spatial CE weight"
    )
    p.add_argument(
        "--w_dup_av",
        type=float,
        default=0.0,
        help="AV-only duplicate-slot penalty weight",
    )
    p.add_argument(
        "--use_text_adapter",
        action="store_true",
        help="Adapt cached SigLIP2 text embeddings with a small residual MLP.",
    )
    # Cross-modal contrastive weights (per pair: clip + slot + batch)
    p.add_argument(
        "--w_av",
        type=float,
        default=1.0,
        help="A↔V cross-modal weight (clip=1x, slot=1x, batch=0.5x)",
    )
    p.add_argument(
        "--w_clip_av",
        type=float,
        default=None,
        help="Override A↔V clip-level loss weight (defaults to --w_av)",
    )
    p.add_argument(
        "--w_slot_av",
        type=float,
        default=None,
        help="Override A↔V within-sample slot loss weight (defaults to --w_av)",
    )
    p.add_argument(
        "--w_batch_av",
        type=float,
        default=0.0,
        help="A↔V batch-aggregate loss weight",
    )
    p.add_argument("--w_at", type=float, default=0.5, help="A↔T cross-modal weight")
    p.add_argument(
        "--w_clip_at",
        type=float,
        default=None,
        help="Override A↔T clip-level loss weight (defaults to --w_at)",
    )
    p.add_argument(
        "--w_slot_at",
        type=float,
        default=None,
        help="Override A↔T within-sample slot loss weight (defaults to --w_at)",
    )
    p.add_argument("--w_vt", type=float, default=0.5, help="V↔T cross-modal weight")
    p.add_argument(
        "--w_clip_vt",
        type=float,
        default=None,
        help="Override V↔T clip-level loss weight (defaults to --w_vt)",
    )
    p.add_argument(
        "--w_slot_vt",
        type=float,
        default=None,
        help="Override V↔T within-sample slot loss weight (defaults to --w_vt)",
    )
    p.add_argument(
        "--w_xbatch_av",
        type=float,
        default=0.0,
        help="Cross-batch A↔V slot contrastive weight",
    )
    p.add_argument(
        "--w_xbatch_at",
        type=float,
        default=0.0,
        help="Cross-batch A↔T slot semantic contrastive weight",
    )
    p.add_argument(
        "--w_xbatch_vt",
        type=float,
        default=0.0,
        help="Cross-batch V↔T slot semantic contrastive weight",
    )
    p.add_argument(
        "--loss_impl",
        type=str,
        choices=["auto", "joint", "joint_v2"],
        default="auto",
        help=(
            "Loss implementation. auto uses JointLossV2 when xbatch weights are "
            "nonzero, otherwise JointLoss. joint_v2 can be forced for matched "
            "no-xbatch ablations."
        ),
    )
    p.add_argument(
        "--w_sphere_rel_azi",
        type=float,
        default=0.0,
        help="Sphere360 paired augmentation azimuth consistency weight.",
    )
    p.add_argument(
        "--w_sphere_rel_elev",
        type=float,
        default=0.0,
        help="Sphere360 paired augmentation elevation consistency weight.",
    )
    p.add_argument(
        "--sphere_rel_sem_thresh",
        type=float,
        default=0.55,
        help="Minimum matched semantic cosine for applying paired sphere consistency.",
    )
    p.add_argument(
        "--sphere360_rel_mode",
        type=str,
        choices=["replace", "mix"],
        default="replace",
        help="How sphere360 relative azimuth/elevation losses interact with absolute "
        "sphere supervision when --w_sphere_rel_* > 0. "
        "'replace' keeps legacy behavior and disables sphere absolute CE for that axis; "
        "'mix' keeps both relative and absolute losses active.",
    )
    p.add_argument(
        "--front_only",
        action="store_true",
        help="Sphere360 only: keep objects whose azimuth is within [-90, 90].",
    )

    # Curriculum schedule
    p.add_argument(
        "--xm_av_start",
        type=int,
        default=0,
        help="Epoch to start ramping in A↔V cross-modal losses (0=no delay)",
    )
    p.add_argument(
        "--xm_txt_start",
        type=int,
        default=0,
        help="Epoch to start ramping in A↔T / V↔T cross-modal losses (0=no delay)",
    )
    p.add_argument(
        "--xm_ramp",
        type=int,
        default=1,
        help="Number of epochs over which cross-modal weights ramp 0→1",
    )

    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument(
        "--load_ckpt",
        type=str,
        default=None,
        help="Load joint model weights from a checkpoint without restoring optimizer or epoch state.",
    )
    p.add_argument(
        "--val_every",
        type=int,
        default=0,
        help="Run validation & save checkpoint every N training steps (0=epoch-only)",
    )
    args = p.parse_args()

    # Default val_batch_size to half training batch_size
    if args.val_batch_size is None:
        args.val_batch_size = max(1, args.batch_size // 2)

    # Auto-set use_* flags based on mode
    if args.mode == "joint":
        args.use_av = bool(getattr(args, "data_dir", None))
        args.use_audio = True
        args.use_visual = True
        args.use_text = bool(getattr(args, "scene_dir", None))
    elif args.mode == "audio_only":
        args.use_av = False
        args.use_audio = True
        args.use_visual = False
        args.use_text = False
    elif args.mode == "visual_only":
        args.use_av = False
        args.use_audio = False
        args.use_visual = True
        args.use_text = False
    elif args.mode == "text_only":
        args.use_av = False
        args.use_audio = False
        args.use_visual = False
        args.use_text = True

    return args


def train_one_epoch(
    model,
    loss_fn,
    dl,
    optimizer,
    device,
    epoch,
    gs,
    total_steps,
    args,
    log,
    is_joint,
    val_dls=None,
    rank=0,
    best_score=0.0,
    save_dir=None,
    tb_writer=None,
):
    model.train()
    base = model.module if hasattr(model, "module") else model

    # Keep frozen text encoder in eval mode
    if is_joint and base.text_model is not None:
        base.text_model.text_model.eval()
    elif not is_joint and hasattr(base, "text_model") and base.text_model is not None:
        base.text_model.eval()

    metrics = {}
    t0 = time.time()
    nb = len(dl)

    for bi, batch in enumerate(dl):
        loss = torch.tensor(0.0, device=device)
        det = {}
        adapter_reg = torch.tensor(0.0, device=device)

        # --- Cross-modal AVT (joint mode: audio + visual + text on AV data) ---
        if "av" in batch:
            d = batch["av"]
            spa = {k: d[f"{k}_labels"].to(device) for k in ["azi", "elev", "dist"]}
            if bi == 0:
                av_counts = d["source_mask"].sum(dim=1).tolist()
                msg = (
                    f"[AV supervision] epoch={epoch+1} "
                    f"base_counts={av_counts[:8]}"
                )
                if "source_mask_audio" in d:
                    audio_counts = d["source_mask_audio"].sum(dim=1).tolist()
                    msg += f" audio_counts={audio_counts[:8]}"
                if "source_mask_visual" in d:
                    visual_counts = d["source_mask_visual"].sum(dim=1).tolist()
                    msg += f" visual_counts={visual_counts[:8]}"
                if "source_mask_audio" in d and "source_mask_visual" in d:
                    msg += (
                        f" means(base/audio/visual)="
                        f"{d['source_mask'].sum(dim=1).float().mean().item():.2f}/"
                        f"{d['source_mask_audio'].sum(dim=1).float().mean().item():.2f}/"
                        f"{d['source_mask_visual'].sum(dim=1).float().mean().item():.2f}"
                    )
                log(msg)
            sem_a, spa_a, sem_v, spa_v = model(
                d["audio_wav"].to(device), d["vis_features"].to(device), source_sr=32000
            )

            # Run text model on clause_texts if available and text model exists
            text_out = None
            if (
                is_joint
                and base.text_model is not None
                and "clause_texts" in d
                and d["clause_texts"] is not None
            ):
                text_out = base.forward_text(
                    d["clause_texts"], d["source_mask"].to(device), device=device
                )

            text_embs = d["text_embs"].to(device)
            text_embs_audio = (
                d["text_embs_audio"].to(device) if "text_embs_audio" in d else None
            )
            text_embs_visual = (
                d["text_embs_visual"].to(device) if "text_embs_visual" in d else None
            )
            scene_feat = d["scene_feat"].to(device)
            if hasattr(base, "adapt_text_features"):
                text_embs, reg = base.adapt_text_features(
                    text_embs, d["source_mask"].to(device), epoch=epoch
                )
                adapter_reg = adapter_reg + reg
                if text_embs_audio is not None and "source_mask_audio" in d:
                    text_embs_audio, reg = base.adapt_text_features(
                        text_embs_audio,
                        d["source_mask_audio"].to(device),
                        epoch=epoch,
                    )
                    adapter_reg = adapter_reg + reg
                if text_embs_visual is not None and "source_mask_visual" in d:
                    text_embs_visual, reg = base.adapt_text_features(
                        text_embs_visual,
                        d["source_mask_visual"].to(device),
                        epoch=epoch,
                    )
                    adapter_reg = adapter_reg + reg
                scene_feat, reg = base.adapt_text_features(
                    scene_feat, d["has_scene"].to(device), epoch=epoch
                )
                adapter_reg = adapter_reg + reg

            l, dd = loss_fn.full_avt_loss(
                sem_a,
                spa_a,
                sem_v,
                spa_v,
                text_out,
                text_embs,
                d["source_mask"].to(device),
                d["n_events"].to(device),
                spa,
                scene_feat=scene_feat,
                has_scene=d["has_scene"].to(device),
                epoch=epoch,
                text_embs_audio=text_embs_audio,
                source_mask_audio=(
                    d["source_mask_audio"].to(device)
                    if "source_mask_audio" in d
                    else None
                ),
                spatial_labels_audio=(
                    {
                        k: d[f"{k}_labels_audio"].to(device)
                        for k in ["azi", "elev", "dist"]
                    }
                    if "azi_labels_audio" in d
                    else None
                ),
                text_embs_visual=text_embs_visual,
                source_mask_visual=(
                    d["source_mask_visual"].to(device)
                    if "source_mask_visual" in d
                    else None
                ),
                spatial_labels_visual=(
                    {
                        k: d[f"{k}_labels_visual"].to(device)
                        for k in ["azi", "elev", "dist"]
                    }
                    if "azi_labels_visual" in d
                    else None
                ),
                audio_active_mask=(
                    d["audio_active"].to(device) if "audio_active" in d else None
                ),
                visual_active_mask=(
                    d["visual_active"].to(device) if "visual_active" in d else None
                ),
                av_contrastive_mask=(
                    d["av_contrastive"].to(device)
                    if "av_contrastive" in d
                    else None
                ),
                clip_at_enabled_mask=(
                    d["clip_at_enabled"].to(device)
                    if "clip_at_enabled" in d
                    else None
                ),
                clip_vt_enabled_mask=(
                    d["clip_vt_enabled"].to(device)
                    if "clip_vt_enabled" in d
                    else None
                ),
                batch_at_enabled_mask=(
                    d["batch_at_enabled"].to(device)
                    if "batch_at_enabled" in d
                    else None
                ),
                batch_vt_enabled_mask=(
                    d["batch_vt_enabled"].to(device)
                    if "batch_vt_enabled" in d
                    else None
                ),
                audio_conf_positive_only_mask=(
                    d["audio_conf_positive_only"].to(device)
                    if "audio_conf_positive_only" in d
                    else None
                ),
                visual_conf_positive_only_mask=(
                    d["visual_conf_positive_only"].to(device)
                    if "visual_conf_positive_only" in d
                    else None
                ),
                sphere_mask=(d["is_sphere"].to(device) if "is_sphere" in d else None),
                disable_sphere_abs_azi=(
                    args.sphere360_rel_mode == "replace" and args.w_sphere_rel_azi > 0
                ),
                disable_sphere_abs_elev=(
                    args.sphere360_rel_mode == "replace"
                    and args.w_sphere_rel_elev > 0
                ),
                xbatch_av_mask=(
                    d["xbatch_av_enabled"].to(device)
                    if "xbatch_av_enabled" in d
                    else None
                ),
                xbatch_at_mask=(
                    d["xbatch_at_enabled"].to(device)
                    if "xbatch_at_enabled" in d
                    else None
                ),
                xbatch_vt_mask=(
                    d["xbatch_vt_enabled"].to(device)
                    if "xbatch_vt_enabled" in d
                    else None
                ),
            )
            loss = loss + l
            det.update({f"av_{k}": v.item() for k, v in dd.items()})
            if (
                (args.w_sphere_rel_azi > 0 or args.w_sphere_rel_elev > 0)
                and "pair_available" in d
                and d["pair_available"].any()
            ):
                pair_keep_cpu = d["pair_available"].bool()
                pair_keep = pair_keep_cpu.to(device)
                pair_audio = d["pair_audio_wav"][pair_keep_cpu].to(device)
                if is_joint:
                    sem_a_pair, spa_a_pair = base.forward_audio(
                        pair_audio, source_sr=32000
                    )
                else:
                    sem_a_pair, spa_a_pair = base.forward_full(
                        pair_audio, source_sr=32000
                    )
                l_pair_azi, l_pair_elev, n_pair = _sphere_pair_consistency_loss(
                    _slice_modal_outputs(sem_a, pair_keep),
                    _slice_modal_outputs(spa_a, pair_keep),
                    sem_a_pair,
                    spa_a_pair,
                    text_embs[pair_keep],
                    d["source_mask"][pair_keep_cpu].to(device),
                    d["pair_source_mask"][pair_keep_cpu].to(device),
                    d["azi_labels"][pair_keep_cpu].to(device),
                    d["elev_labels"][pair_keep_cpu].to(device),
                    d["pair_azi_labels"][pair_keep_cpu].to(device),
                    d["pair_elev_labels"][pair_keep_cpu].to(device),
                    d["pair_delta_azi"][pair_keep_cpu].to(device),
                    d["pair_delta_elev"][pair_keep_cpu].to(device),
                    sem_threshold=args.sphere_rel_sem_thresh,
                )
                loss = (
                    loss
                    + args.w_sphere_rel_azi * l_pair_azi
                    + args.w_sphere_rel_elev * l_pair_elev
                )
                det["av_sphere_rel_azi"] = l_pair_azi.item()
                det["av_sphere_rel_elev"] = l_pair_elev.item()
                det["av_sphere_rel_pairs"] = float(n_pair)

        # --- RIR audio ---
        # RIR-specific: incomplete GT → positive-only confidence,
        # spatial only when sem_sim > 0.7, ban elevation & distance
        if "rir" in batch:
            d = batch["rir"]
            if is_joint:
                sem, spa = base.forward_audio(
                    d["audio_wav"].to(device), source_sr=32000
                )
            else:
                sem, spa = base.forward_full(d["audio_wav"].to(device), source_sr=32000)
            text_embs = d["text_embs"].to(device)
            if hasattr(base, "adapt_text_features"):
                text_embs, reg = base.adapt_text_features(
                    text_embs, d["source_mask"].to(device), epoch=epoch
                )
                adapter_reg = adapter_reg + reg
            l, dd = loss_fn.audio_only_loss(
                sem,
                spa,
                text_embs,
                d["source_mask"].to(device),
                d["n_sources"].to(device),
                d["azi_labels"].to(device),
                d["elev_labels"].to(device),
                d["dist_labels"].to(device),
                conf_positive_only=True,
                elev_scale=0.0,
                dist_scale=0.0,
                spatial_sim_threshold=0.7,
                epoch=epoch,
            )
            loss = loss + l
            det.update(
                {
                    f"rir_{k}": v.item() if hasattr(v, "item") else v
                    for k, v in dd.items()
                }
            )

        # --- Binaural audio (data_2sample, audio-only mode) ---
        if "binaural" in batch:
            d = batch["binaural"]
            if is_joint:
                sem, spa = base.forward_audio(
                    d["audio_wav"].to(device), source_sr=32000
                )
            else:
                sem, spa = base.forward_full(d["audio_wav"].to(device), source_sr=32000)
            text_embs = d["text_embs"].to(device)
            if hasattr(base, "adapt_text_features"):
                text_embs, reg = base.adapt_text_features(
                    text_embs, d["source_mask"].to(device), epoch=epoch
                )
                adapter_reg = adapter_reg + reg
            l, dd = loss_fn.audio_only_loss(
                sem,
                spa,
                text_embs,
                d["source_mask"].to(device),
                d["n_sources"].to(device),
                d["azi_labels"].to(device),
                d["elev_labels"].to(device),
                d["dist_labels"].to(device),
                epoch=epoch,
            )
            loss = loss + l
            det.update(
                {
                    f"bin_{k}": v.item() if hasattr(v, "item") else v
                    for k, v in dd.items()
                }
            )

        # --- Sphere360 audio (audio-only mode) ---
        if "sphere" in batch:
            d = batch["sphere"]
            if is_joint:
                sem, spa = base.forward_audio(
                    d["audio_wav"].to(device), source_sr=32000
                )
            else:
                sem, spa = base.forward_full(d["audio_wav"].to(device), source_sr=32000)
            text_embs = d["text_embs"].to(device)
            if hasattr(base, "adapt_text_features"):
                text_embs, reg = base.adapt_text_features(
                    text_embs, d["source_mask"].to(device), epoch=epoch
                )
                adapter_reg = adapter_reg + reg
            l, dd = loss_fn.audio_only_loss(
                sem,
                spa,
                text_embs,
                d["source_mask"].to(device),
                d["n_sources"].to(device),
                d["azi_labels"].to(device),
                d["elev_labels"].to(device),
                d["dist_labels"].to(device),
                epoch=epoch,
            )
            loss = loss + l
            det.update(
                {
                    f"sph_{k}": v.item() if hasattr(v, "item") else v
                    for k, v in dd.items()
                }
            )

        # --- AudioCaps (semantic only) ---
        if "audiocaps" in batch:
            d = batch["audiocaps"]
            if is_joint:
                sem = base.forward_audio_semantic_only(
                    d["audio_wav"].to(device), source_sr=16000
                )
            else:
                sem = base.forward_semantic_only(
                    d["audio_wav"].to(device), source_sr=16000
                )
            l, dd = loss_fn.audio_only_loss(
                sem,
                None,
                d["event_emb"].to(device),
                d["event_mask"].to(device),
                d["n_events"].to(device),
                None,
                None,
                None,
                caption_emb=d["caption_emb"].to(device),
                clip_only=getattr(args, "audiocaps_clip_only", False),
                sem_weight_override=args.w_audiocaps_sem,
                epoch=epoch,
            )
            loss = loss + l
            det.update(
                {
                    f"ac_{k}": v.item() if hasattr(v, "item") else v
                    for k, v in dd.items()
                }
            )

        # --- Visual only ---
        if "visual" in batch:
            d = batch["visual"]
            if is_joint:
                sem, spa = base.forward_visual(d["vis_features"].to(device))
            else:
                sem, spa = base(d["vis_features"].to(device))
            clip_only_mask = None
            if getattr(args, "coco_clip_only", False) and "dist_reliable" in d:
                clip_only_mask = ~d["dist_reliable"].to(device).bool()
            text_embs = d["text_embs"].to(device)
            scene_feat = d["scene_feat"].to(device)
            if hasattr(base, "adapt_text_features"):
                text_embs, reg = base.adapt_text_features(
                    text_embs, d["source_mask"].to(device), epoch=epoch
                )
                adapter_reg = adapter_reg + reg
                scene_feat, reg = base.adapt_text_features(
                    scene_feat, d["has_scene"].to(device), epoch=epoch
                )
                adapter_reg = adapter_reg + reg
            l, dd = loss_fn.visual_only_loss(
                sem,
                spa,
                text_embs,
                d["source_mask"].to(device),
                d["n_events"].to(device),
                d["azi_labels"].to(device),
                d["elev_labels"].to(device),
                d["dist_labels"].to(device),
                scene_feat=scene_feat,
                has_scene=d["has_scene"].to(device),
                is_flipped=d["is_flipped"].to(device),
                dist_reliable=(
                    d["dist_reliable"].to(device) if "dist_reliable" in d else None
                ),
                clip_only_mask=clip_only_mask,
                sem_weight_override=args.w_coco_sem,
                epoch=epoch,
            )
            loss = loss + l
            det.update({f"vis_{k}": v.item() for k, v in dd.items()})

        # --- Text clause ---
        if "text" in batch:
            d = batch["text"]
            if is_joint:
                out = base.forward_text(
                    d["clause_texts"], d["source_mask"].to(device), device=device
                )
                encode_fn = base.text_model.encode_targets
            else:
                out = base(
                    d["clause_texts"], d["source_mask"].to(device), device=device
                )
                encode_fn = base.encode_targets
            if out is not None:
                tgt = encode_fn(d["target_texts"], d["source_mask"].to(device), device)
                l, dd = loss_fn.text_loss(
                    out,
                    tgt,
                    d["source_mask"].to(device),
                    d["azi_labels"].to(device),
                    d["elev_labels"].to(device),
                    d["dist_labels"].to(device),
                    epoch=epoch,
                )
                loss = loss + l
            det.update({f"txt_{k}": v.item() for k, v in dd.items()})

        loss = loss + adapter_reg
        if adapter_reg.item() > 0:
            det["txt_adapter_preserve"] = adapter_reg.item()

        # --- Backward ---
        lr = get_cosine_lr(gs, args.warmup_steps, total_steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        gs += 1

        for k, v in det.items():
            metrics[k] = metrics.get(k, 0.0) + v
        metrics["total"] = metrics.get("total", 0.0) + loss.item()
        metrics["n"] = metrics.get("n", 0) + 1

        # --- Build grouped summaries for compact one-line console log ---
        groups = {}
        if any(k.startswith("av_") for k in det):
            sp_scale = loss_fn.spatial_scale(epoch) if hasattr(loss_fn, "spatial_scale") else 1.0
            xm_av_scale = loss_fn.xm_av_scale(epoch) if hasattr(loss_fn, "xm_av_scale") else 1.0
            xm_txt_scale = loss_fn.xm_txt_scale(epoch) if hasattr(loss_fn, "xm_txt_scale") else 1.0
            w = getattr(loss_fn, "w", {})
            groups["av_clip"] = xm_av_scale * w.get("clip_av", 0.0) * det.get("av_clip_av", 0)
            groups["at_clip"] = xm_txt_scale * w.get("clip_at", 0.0) * det.get("av_clip_at", 0)
            groups["vt_clip"] = xm_txt_scale * w.get("clip_vt", 0.0) * det.get("av_clip_vt", 0)
            groups["av_xm"] = (
                xm_av_scale
                * w.get("xbatch_av", 0.0)
                * (
                    det.get("av_xb_av_sem", 0)
                    + det.get("av_xb_av_azi", 0)
                    + 0.5 * det.get("av_xb_av_elev", 0)
                    + 0.5 * det.get("av_xb_av_dist", 0)
                )
            )
            groups["at_slot_align"] = (
                w.get("sem", 0.0) * det.get("av_a_sem", 0)
                + sp_scale * w.get("azi", 0.0) * det.get("av_a_azi", 0)
                + sp_scale * w.get("elev", 0.0) * det.get("av_a_elev", 0)
                + sp_scale * w.get("dist", 0.0) * det.get("av_a_dist", 0)
                + w.get("conf", 0.0) * det.get("av_a_conf", 0)
            )
            groups["vt_slot_align"] = (
                w.get("sem", 0.0) * det.get("av_v_sem", 0)
                + sp_scale * w.get("azi", 0.0) * det.get("av_v_azi", 0)
                + sp_scale * w.get("elev", 0.0) * det.get("av_v_elev", 0)
                + sp_scale * w.get("dist", 0.0) * det.get("av_v_dist", 0)
                + w.get("conf", 0.0) * det.get("av_v_conf", 0)
            )
            groups["at_ce"] = (
                xm_txt_scale * sp_scale * w.get("slot_at", 0.0) * det.get("av_slot_at", 0)
            )
            groups["vt_ce"] = (
                xm_txt_scale * sp_scale * w.get("slot_vt", 0.0) * det.get("av_slot_vt", 0)
            )
            if w.get("dup_av", 0.0) > 0:
                groups["av_dup"] = w.get("dup_av", 0.0) * det.get("av_dup_av", 0)
                groups["av_dup_raw"] = det.get("av_dup_av", 0)
            if args.w_sphere_rel_azi > 0 or args.w_sphere_rel_elev > 0:
                groups["sphere_rel"] = (
                    args.w_sphere_rel_azi * det.get("av_sphere_rel_azi", 0)
                    + args.w_sphere_rel_elev * det.get("av_sphere_rel_elev", 0)
                )
                if det.get("av_sphere_rel_pairs", 0) > 0:
                    groups["sphere_pairs"] = det.get("av_sphere_rel_pairs", 0)
        if any(k.startswith("rir_") for k in det):
            groups["rir"] = (
                det.get("rir_a_sem", 0)
                + det.get("rir_a_azi", 0)
                + det.get("rir_a_conf", 0)
            )
            rir_spa_t = det.get("rir_n_spa_total", 0)
            if rir_spa_t > 0:
                groups["rir_spa%"] = det.get("rir_n_spa_valid", 0) / rir_spa_t * 100
        if any(k.startswith("bin_") for k in det):
            groups["bin"] = (
                det.get("bin_a_sem", 0)
                + det.get("bin_a_azi", 0)
                + det.get("bin_a_conf", 0)
            )
        if any(k.startswith("sph_") for k in det):
            groups["sph"] = (
                det.get("sph_a_sem", 0)
                + det.get("sph_a_azi", 0)
                + det.get("sph_a_conf", 0)
            )
        if any(k.startswith("ac_") for k in det):
            groups["ac"] = det.get("ac_a_sem", 0) + det.get("ac_a_conf", 0)
            groups["ac_clip"] = (
                getattr(loss_fn, "w", {}).get("clip_at", 0.0)
                * det.get("ac_a_clip", 0)
            )
        if any(k.startswith("vis_") for k in det):
            groups["vis"] = (
                det.get("vis_v_sem", 0)
                + det.get("vis_v_azi", 0)
                + det.get("vis_v_conf", 0)
            )
            groups["vis_clip"] = (
                getattr(loss_fn, "w", {}).get("clip_vt", 0.0)
                * det.get("vis_v_clip", 0)
            )
        if any(k.startswith("txt_") for k in det):
            groups["txt"] = det.get("txt_t_sem", 0) + det.get("txt_t_azi", 0)

        eta = (time.time() - t0) / (bi + 1) * (nb - bi - 1)
        parts = [f"s{gs} B{bi+1}/{nb} ETA={eta:.0f}s lr={lr:.2e} tot={loss.item():.4f}"]
        for k in [
            "av_clip",
            "at_clip",
            "vt_clip",
            "av_xm",
            "av_dup",
            "av_dup_raw",
            "at_slot_align",
            "vt_slot_align",
            "at_ce",
            "vt_ce",
            "rir",
            "rir_spa%",
            "bin",
            "sph",
            "ac",
            "ac_clip",
            "vis",
            "vis_clip",
            "txt",
        ]:
            if k in groups:
                if k == "rir_spa%":
                    parts.append(f"{k}={groups[k]:.0f}")
                else:
                    parts.append(f"{k}={groups[k]:.3f}")
        log("  " + " ".join(parts))

        # --- TensorBoard: per-step (grouped) ---
        if tb_writer is not None:
            tb_writer.add_scalar("train/total_loss", loss.item(), gs)
            tb_writer.add_scalar("train/lr", lr, gs)
            for k, v in groups.items():
                tb_writer.add_scalar(f"train/{k}", v, gs)
            # Also log individual components under detail/ for drill-down
            for k, v in det.items():
                tb_writer.add_scalar(f"detail/{k}", v, gs)

        # --- Step-level validation & checkpoint ---
        if args.val_every > 0 and gs % args.val_every == 0 and val_dls is not None:
            t_val = time.time()
            val_m = run_validation(model, val_dls, device, rank)
            log(
                f"\n=== Step-val step={gs} ({time.time()-t_val:.0f}s) ==="
                f"\n{format_val_log(val_m)}"
            )
            combined = val_m.get("combined", 0.0)
            is_best = combined > best_score
            if is_best:
                best_score = combined
            if is_main(rank) and save_dir is not None:
                ckpt = {
                    "epoch": epoch,
                    "global_step": gs,
                    "best_score": best_score,
                    "model_state_dict": base.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metrics": val_m,
                    "mode": args.mode,
                    "config": vars(args),
                }
                torch.save(ckpt, save_dir / "latest.pt")
                if is_best:
                    torch.save(ckpt, save_dir / "best.pt")
                    log(f"  * Step-val saved best.pt (score={best_score:.4f})")
            # TensorBoard: step-level val
            if tb_writer is not None:
                for k, v in val_m.items():
                    tb_writer.add_scalar(f"val/{k}", v, gs)
            model.train()
            if is_joint and base is not None and base.text_model is not None:
                base.text_model.text_model.eval()

    n = max(metrics.pop("n", 1), 1)
    return {k: v / n for k, v in metrics.items()}, gs, best_score


def main():
    args = parse_args()
    rank, world_size, local_rank, is_ddp = setup_ddp()
    set_seed(args.seed + rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    if is_main(rank):
        save_dir.mkdir(parents=True, exist_ok=True)
    # Logger: fresh start truncates log, resume appends
    is_fresh = args.resume_from is None
    log = Logger(save_dir / "train_log.txt", rank, truncate=is_fresh)
    if is_main(rank):
        save_config(args, save_dir)
        log(f"Mode={args.mode}, DDP={is_ddp}, World={world_size}, Device={device}")
        log("Unified spatial bins: 14 azi / 5 elev / 4 dist for all modalities")
        gt_slot_msg = args.max_gt_slots if args.max_gt_slots is not None else "auto"
        log(f"Pred slots={args.n_slots}, max GT slots={gt_slot_msg}")
        if args.xm_av_start > 0 or args.xm_txt_start > 0:
            log(
                f"Curriculum: per-modal only → A↔V at epoch {args.xm_av_start}"
                f" → A↔T/V↔T at epoch {args.xm_txt_start}"
                f" (ramp={args.xm_ramp} epochs)"
            )
        if args.sphere360_dir:
            log(
                "Sphere360 settings: "
                f"rel_mode={args.sphere360_rel_mode}, front_only={args.front_only}"
            )

    # --- Datasets ---
    train_ds, val_datasets = build_datasets(args, rank)
    train_sampler = DistributedSampler(train_ds, shuffle=True) if is_ddp else None
    train_dl_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": (train_sampler is None),
        "sampler": train_sampler,
        "num_workers": args.num_workers,
        "collate_fn": joint_collate_fn,
        "pin_memory": True,
        "drop_last": True,
    }
    if args.num_workers > 0:
        train_dl_kwargs["persistent_workers"] = True
    train_dl = DataLoader(train_ds, **train_dl_kwargs)
    val_dls = {}
    for name, ds in val_datasets.items():
        sampler = DistributedSampler(ds, shuffle=False) if is_ddp else None
        val_dl_kwargs = {
            "batch_size": args.val_batch_size,
            "shuffle": False,
            "sampler": sampler,
            "num_workers": args.val_num_workers,
            "collate_fn": VAL_COLLATE_MAP.get(name),
            "pin_memory": True,
        }
        if args.val_num_workers > 0:
            val_dl_kwargs["prefetch_factor"] = 1
        val_dls[name] = DataLoader(ds, **val_dl_kwargs)

    # --- Model ---
    model, is_joint = build_model(args, device, rank)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        # Some parameters can participate in multiple forward paths within a
        # single iteration, so DDP needs static graph mode for correct hook
        # bookkeeping. The model keeps graph usage stable across epochs.
        model._set_static_graph()
    base = model.module if is_ddp else model
    audio_proj_params = []
    if hasattr(base, "audio_model") and hasattr(base.audio_model, "audio_proj"):
        audio_proj_params = [
            p for p in base.audio_model.audio_proj.parameters() if p.requires_grad
        ]
    elif hasattr(base, "audio_proj"):
        audio_proj_params = [p for p in base.audio_proj.parameters() if p.requires_grad]

    audio_proj_param_ids = {id(p) for p in audio_proj_params}
    other_trainable = [
        p
        for p in base.parameters()
        if p.requires_grad and id(p) not in audio_proj_param_ids
    ]

    param_groups = []
    if other_trainable:
        param_groups.append(
            {
                "params": other_trainable,
                "lr": args.lr,
                "lr_mult": 1.0,
            }
        )
    if audio_proj_params:
        param_groups.append(
            {
                "params": audio_proj_params,
                "lr": args.lr * args.alignment_lr_mult,
                "lr_mult": args.alignment_lr_mult,
            }
        )

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    any_xbatch = any(
        w > 0 for w in [args.w_xbatch_av, args.w_xbatch_at, args.w_xbatch_vt]
    )
    if args.loss_impl == "auto":
        loss_cls = JointLossV2 if any_xbatch else JointLoss
    elif args.loss_impl == "joint_v2":
        loss_cls = JointLossV2
    else:
        if any_xbatch:
            raise ValueError(
                "--loss_impl joint cannot be used with nonzero --w_xbatch_*; "
                "use --loss_impl auto/joint_v2 or set all xbatch weights to 0."
            )
        loss_cls = JointLoss

    if is_main(rank):
        trainable_params = sum(p.numel() for p in base.parameters() if p.requires_grad)
        log(f"Trainable params: {trainable_params:,}")
        log(
            f"Using {loss_cls.__name__} "
            f"(loss_impl={args.loss_impl}, xbatch av={args.w_xbatch_av}, "
            f"at={args.w_xbatch_at}, vt={args.w_xbatch_vt})"
        )
        if audio_proj_params:
            log(
                "audio_proj lr: "
                f"{args.lr * args.alignment_lr_mult:g} "
                f"({args.alignment_lr_mult:g}x main lr)"
            )

    # --- Loss (expand simplified pair weights into per-component weights) ---
    loss_kwargs = dict(
        n_slots=args.n_slots,
        w_sem=args.w_sem,
        w_conf=args.w_conf,
        w_azi=args.w_spatial,
        w_elev=args.w_spatial * 0.5,
        w_dist=args.w_spatial * 0.5,
        w_text_sem=args.w_text_sem,
        w_text_spa=args.w_text_spa,
        w_dup_av=args.w_dup_av,
        w_clip_av=args.w_clip_av if args.w_clip_av is not None else args.w_av,
        w_slot_av=args.w_slot_av if args.w_slot_av is not None else args.w_av,
        w_batch_av=args.w_batch_av,
        w_clip_at=args.w_clip_at if args.w_clip_at is not None else args.w_at,
        w_slot_at=args.w_slot_at if args.w_slot_at is not None else args.w_at,
        w_batch_at=0.0,
        w_clip_vt=args.w_clip_vt if args.w_clip_vt is not None else args.w_vt,
        w_slot_vt=args.w_slot_vt if args.w_slot_vt is not None else args.w_vt,
        w_batch_vt=0.0,
        xm_av_start=args.xm_av_start,
        xm_txt_start=args.xm_txt_start,
        xm_ramp=args.xm_ramp,
    )
    if loss_cls is JointLossV2:
        loss_kwargs.update(
            w_xbatch_av=args.w_xbatch_av,
            w_xbatch_at=args.w_xbatch_at,
            w_xbatch_vt=args.w_xbatch_vt,
        )
    loss_fn = loss_cls(**loss_kwargs)

    # --- Optional weights-only initialization ---
    if args.load_ckpt:
        lp = (
            save_dir / f"{args.load_ckpt}.pt"
            if args.load_ckpt in ("latest", "best")
            else Path(args.load_ckpt)
        )
        if lp.exists():
            ckpt = torch.load(lp, map_location=device, weights_only=False)
            base.load_state_dict(ckpt.get("model_state_dict", ckpt))
            log(f"Loaded model weights from {lp}")
        else:
            log(f"WARNING: load_ckpt {lp} not found, continuing without loading")

    # --- Resume ---
    gs, best_score, start_epoch = 0, 0.0, 0
    total_steps = len(train_dl) * args.epochs
    if args.resume_from:
        rp = (
            save_dir / f"{args.resume_from}.pt"
            if args.resume_from in ("latest", "best")
            else Path(args.resume_from)
        )
        if rp.exists():
            ckpt = torch.load(rp, map_location=device, weights_only=False)
            base.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            gs = ckpt.get("global_step", 0)
            best_score = ckpt.get("best_score", 0.0)
            start_epoch = ckpt.get("epoch", 0) + 1
            log(f"Resumed from {rp}, epoch={start_epoch}, step={gs}")

    # --- TensorBoard ---
    tb_writer = None
    if is_main(rank) and SummaryWriter is not None:
        tb_writer = SummaryWriter(log_dir=str(save_dir / "tb"))
        log(f"TensorBoard logs → {save_dir / 'tb'}")

    # --- Training loop ---
    for epoch in range(start_epoch, args.epochs):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        if hasattr(train_dl.sampler, "set_epoch"):
            train_dl.sampler.set_epoch(epoch)
        t0 = time.time()
        tm, gs, best_score = train_one_epoch(
            model,
            loss_fn,
            train_dl,
            optimizer,
            device,
            epoch,
            gs,
            total_steps,
            args,
            log,
            is_joint,
            val_dls=val_dls,
            rank=rank,
            best_score=best_score,
            save_dir=save_dir,
            tb_writer=tb_writer,
        )
        log(
            f"\nEpoch {epoch+1}/{args.epochs} ({time.time()-t0:.0f}s) | tot={tm.get('total',0):.4f}"
        )

        # TensorBoard: epoch-level train averages
        if tb_writer is not None:
            for k, v in tm.items():
                tb_writer.add_scalar(f"train_epoch/{k}", v, epoch + 1)

        t1 = time.time()
        val_m = run_validation(model, val_dls, device, rank)
        log(
            f"\n=== Val epoch={epoch+1} ({time.time()-t1:.0f}s) ===\n{format_val_log(val_m)}"
        )

        # TensorBoard: epoch-level val
        if tb_writer is not None:
            for k, v in val_m.items():
                tb_writer.add_scalar(f"val/{k}", v, epoch + 1)

        combined = val_m.get("combined", 0.0)
        is_best = combined > best_score
        if is_best:
            best_score = combined
        if is_main(rank):
            config = vars(args)
            ckpt = {
                "epoch": epoch,
                "global_step": gs,
                "best_score": best_score,
                "model_state_dict": base.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": val_m,
                "mode": args.mode,
                "config": config,
            }
            torch.save(ckpt, save_dir / "latest.pt")
            if is_best:
                torch.save(ckpt, save_dir / "best.pt")
                log(f"  * Saved best.pt (score={best_score:.4f})")
        gc.collect()
        torch.cuda.empty_cache()

    cleanup_ddp()
    if is_main(rank):
        if tb_writer is not None:
            tb_writer.close()
        log("Done!")
        log.close()


if __name__ == "__main__":
    main()
