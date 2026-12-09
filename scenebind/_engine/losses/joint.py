#!/usr/bin/env python3
"""JointLoss — unified loss module with per-component weights.

Set any weight to 0 to disable that loss term.

Cross-modal pairs supported:
  A↔V: clip + slot + batch (existing)
  A↔T: clip + slot + batch (new)
  V↔T: clip + slot + batch (new)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contrastive import (
    crossmodal_slot_losses,
    crossmodal_slot_losses_with_text,
    diagonal_contrastive_loss,
)
from .spatial import (
    confidence_loss,
    semantic_alignment_loss,
    text_semantic_loss,
    text_spatial_loss,
)


def _slice_modal_outputs(modal_out, keep):
    """Slice a model output dict along batch dimension."""
    return {k: v[keep] for k, v in modal_out.items()}


def _resolve_keep(mask, size, device):
    if mask is None:
        return torch.ones(size, dtype=torch.bool, device=device)
    return mask.to(device).bool()


def _build_gt_text_out(text_embs, spatial_labels):
    """Build a GT-based text_out dict for clip_emb mode (no text encoder).

    Uses GT semantic embeddings + GT spatial one-hot labels as "perfect" text
    slot representations, matching the clip_emb evaluation mode in benchmarks.
    """
    azi_oh = F.one_hot(spatial_labels["azi"].long(), 14).float()
    elev_oh = F.one_hot(spatial_labels["elev"].long(), 5).float()
    dist_oh = F.one_hot(spatial_labels["dist"].long(), 4).float()
    return {
        "slot_emb": text_embs,
        "azi_emb": azi_oh,
        "elev_emb": elev_oh,
        "dist_emb": dist_oh,
    }


def _av_duplicate_slot_loss(sem_out, spa_out):
    """Soft duplicate penalty for semantically redundant high-confidence slots."""
    slot_sem = F.normalize(sem_out["slot_emb"].float(), dim=-1)
    sem_sim = torch.matmul(slot_sem, slot_sem.transpose(1, 2)).clamp(min=0.0)

    conf = torch.sigmoid(sem_out["confidence"].float())
    conf_pair = torch.sqrt((conf.unsqueeze(2) * conf.unsqueeze(1)).clamp(min=1e-8))
    active = conf > 0.05

    pair_score = sem_sim * conf_pair
    n_slots = pair_score.shape[1]
    pair_mask = torch.triu(
        torch.ones(n_slots, n_slots, dtype=torch.bool, device=pair_score.device),
        diagonal=1,
    )
    active_pair_mask = (
        pair_mask.unsqueeze(0)
        & active.unsqueeze(2)
        & active.unsqueeze(1)
    )
    if not active_pair_mask.any():
        return pair_score.new_tensor(0.0)
    return pair_score[active_pair_mask].mean()


class JointLoss(nn.Module):
    """Unified loss with per-component weights.

    Weight keys:
      Per-modal:
        w_sem, w_conf, w_azi, w_elev, w_dist, w_text_sem, w_text_spa

      Cross-modal A↔V:
        w_clip_av, w_slot_av, w_batch_av

      Cross-modal A↔T:
        w_clip_at, w_slot_at, w_batch_at

      Cross-modal V↔T:
        w_clip_vt, w_slot_vt, w_batch_vt
    """

    def __init__(
        self,
        n_slots=50,
        temp=0.07,
        # per-modal
        w_sem=1.0,
        w_conf=2.0,
        w_azi=1.0,
        w_elev=0.5,
        w_dist=0.5,
        w_text_sem=0.0,
        w_text_spa=0.0,
        w_dup_av=0.0,
        # cross-modal A↔V
        w_clip_av=1.0,
        w_slot_av=1.0,
        w_batch_av=0.0,
        # cross-modal A↔T
        w_clip_at=0.5,
        w_slot_at=0.5,
        w_batch_at=0.3,
        # cross-modal V↔T
        w_clip_vt=0.5,
        w_slot_vt=0.5,
        w_batch_vt=0.3,
        # legacy aliases (map to A↔V)
        w_clip_xm=None,
        w_slot_xm=None,
        w_batch_xm=None,
        # schedule
        spatial_warmup_epochs=3,
        contrastive_feature="hybrid",
        # curriculum: epoch boundaries for cross-modal ramp-in
        #   Phase 1 [0, xm_av_start): per-modal only, no cross-modal
        #   Phase 2 [xm_av_start, xm_av_start+xm_ramp): A↔V ramps 0→1
        #   Phase 3 [xm_txt_start, xm_txt_start+xm_ramp): A↔T, V↔T ramps 0→1
        xm_av_start=0,
        xm_txt_start=0,
        xm_ramp=1,
    ):
        super().__init__()
        self.n_slots = n_slots
        self.temp = temp
        self.w = dict(
            sem=w_sem,
            conf=w_conf,
            azi=w_azi,
            elev=w_elev,
            dist=w_dist,
            text_sem=w_text_sem,
            text_spa=w_text_spa,
            dup_av=w_dup_av,
            clip_av=w_clip_xm if w_clip_xm is not None else w_clip_av,
            slot_av=w_slot_xm if w_slot_xm is not None else w_slot_av,
            batch_av=w_batch_xm if w_batch_xm is not None else w_batch_av,
            clip_at=w_clip_at,
            slot_at=w_slot_at,
            batch_at=w_batch_at,
            clip_vt=w_clip_vt,
            slot_vt=w_slot_vt,
            batch_vt=w_batch_vt,
        )
        self.spatial_warmup_epochs = spatial_warmup_epochs
        self.contrastive_feature = contrastive_feature
        self.xm_av_start = xm_av_start
        self.xm_txt_start = xm_txt_start
        self.xm_ramp = max(xm_ramp, 1)

    def spatial_scale(self, epoch):
        return min(epoch / max(self.spatial_warmup_epochs, 1), 1.0)

    def xm_av_scale(self, epoch):
        """Cross-modal A↔V scale: 0 before xm_av_start, ramps to 1 over xm_ramp epochs."""
        if epoch < self.xm_av_start:
            return 0.0
        return min((epoch - self.xm_av_start) / self.xm_ramp, 1.0)

    def xm_txt_scale(self, epoch):
        """Cross-modal A↔T / V↔T scale: 0 before xm_txt_start, ramps to 1 over xm_ramp epochs."""
        if epoch < self.xm_txt_start:
            return 0.0
        return min((epoch - self.xm_txt_start) / self.xm_ramp, 1.0)

    # ------------------------------------------------------------------
    # Full AVT loss (for AV data with text annotations)
    # ------------------------------------------------------------------

    def full_avt_loss(
        self,
        sem_a,
        spa_a,
        sem_v,
        spa_v,
        text_out,
        text_embs,
        source_mask,
        n_events,
        spatial_labels,
        scene_feat=None,
        has_scene=None,
        epoch=0,
        text_embs_audio=None,
        source_mask_audio=None,
        spatial_labels_audio=None,
        text_embs_visual=None,
        source_mask_visual=None,
        spatial_labels_visual=None,
        audio_active_mask=None,
        visual_active_mask=None,
        av_contrastive_mask=None,
        clip_at_enabled_mask=None,
        clip_vt_enabled_mask=None,
        batch_at_enabled_mask=None,
        batch_vt_enabled_mask=None,
        audio_conf_positive_only_mask=None,
        visual_conf_positive_only_mask=None,
        xbatch_av_mask=None,
        xbatch_at_mask=None,
        xbatch_vt_mask=None,
        sphere_mask=None,
        disable_sphere_abs_azi=False,
        disable_sphere_abs_elev=False,
    ):
        """Full A+V+T loss for AV data that also has text annotations.

        Computes:
          1. Per-modal: audio sem/spatial/conf, visual sem/spatial/conf, text sem/spatial
          2. A↔V: clip + slot + batch contrastive
          3. A↔T: clip + slot + batch contrastive (uses audio-specific GT if provided)
          4. V↔T: clip + slot + batch contrastive (uses visual-specific GT if provided)
        """
        dev = sem_a["slot_emb"].device
        sp = self.spatial_scale(epoch)
        xm_av = self.xm_av_scale(epoch)
        xm_txt = self.xm_txt_scale(epoch)
        B = sem_a["slot_emb"].shape[0]
        azi = spatial_labels["azi"]
        elev = spatial_labels["elev"]
        dist_ = spatial_labels["dist"]
        te_at = text_embs_audio if text_embs_audio is not None else text_embs
        sm_at = source_mask_audio if source_mask_audio is not None else source_mask
        sp_at = (
            spatial_labels_audio if spatial_labels_audio is not None else spatial_labels
        )
        te_vt = text_embs_visual if text_embs_visual is not None else text_embs
        sm_vt = source_mask_visual if source_mask_visual is not None else source_mask
        sp_vt = (
            spatial_labels_visual
            if spatial_labels_visual is not None
            else spatial_labels
        )
        audio_keep = _resolve_keep(audio_active_mask, B, dev)
        visual_keep = _resolve_keep(visual_active_mask, B, dev)
        av_keep = _resolve_keep(av_contrastive_mask, B, dev)
        clip_at_keep = audio_keep & _resolve_keep(clip_at_enabled_mask, B, dev)
        clip_vt_keep = visual_keep & _resolve_keep(clip_vt_enabled_mask, B, dev)
        batch_at_keep = audio_keep & _resolve_keep(batch_at_enabled_mask, B, dev)
        batch_vt_keep = visual_keep & _resolve_keep(batch_vt_enabled_mask, B, dev)
        sphere_keep = (
            _resolve_keep(sphere_mask, B, dev)
            if sphere_mask is not None
            else torch.zeros(B, dtype=torch.bool, device=dev)
        )

        # --- (1) Per-modal losses ---
        if audio_keep.any():
            sem_a_keep = _slice_modal_outputs(sem_a, audio_keep)
            spa_a_keep = _slice_modal_outputs(spa_a, audio_keep)
            sp_at_keep = {k: v[audio_keep] for k, v in sp_at.items()}
            audio_azi_valid = (
                ~sphere_keep[audio_keep] if disable_sphere_abs_azi else None
            )
            audio_elev_valid = (
                ~sphere_keep[audio_keep] if disable_sphere_abs_elev else None
            )
            la_sem, la_azi, la_elev, la_dist, a_mi, a_svm, _, _ = (
                semantic_alignment_loss(
                    sem_a_keep["slot_emb"],
                    sem_a_keep["confidence"],
                    te_at[audio_keep],
                    sm_at[audio_keep],
                    spa_a_keep["azi_logits"],
                    spa_a_keep["elev_logits"],
                    spa_a_keep["dist_logits"],
                    sp_at_keep["azi"],
                    sp_at_keep["elev"],
                    sp_at_keep["dist"],
                    spatial_match_weight=sp * 0.5,
                    azi_valid_mask=audio_azi_valid,
                    elev_valid_mask=audio_elev_valid,
                )
            )
            la_conf = confidence_loss(
                sem_a_keep["confidence"],
                n_events[audio_keep],
                self.n_slots,
                a_mi,
                conf_positive_only_mask=(
                    audio_conf_positive_only_mask[audio_keep]
                    if audio_conf_positive_only_mask is not None
                    else None
                ),
                spatial_valid_matched=a_svm,
            )
        else:
            la_sem = la_azi = la_elev = la_dist = la_conf = torch.tensor(
                0.0, device=dev
            )

        if visual_keep.any():
            sem_v_keep = _slice_modal_outputs(sem_v, visual_keep)
            spa_v_keep = _slice_modal_outputs(spa_v, visual_keep)
            sp_vt_keep = {k: v[visual_keep] for k, v in sp_vt.items()}
            visual_azi_valid = (
                ~sphere_keep[visual_keep] if disable_sphere_abs_azi else None
            )
            visual_elev_valid = (
                ~sphere_keep[visual_keep] if disable_sphere_abs_elev else None
            )
            lv_sem, lv_azi, lv_elev, lv_dist, v_mi, v_svm, _, _ = (
                semantic_alignment_loss(
                    sem_v_keep["slot_emb"],
                    sem_v_keep["confidence"],
                    te_vt[visual_keep],
                    sm_vt[visual_keep],
                    spa_v_keep["azi_logits"],
                    spa_v_keep["elev_logits"],
                    spa_v_keep["dist_logits"],
                    sp_vt_keep["azi"],
                    sp_vt_keep["elev"],
                    sp_vt_keep["dist"],
                    spatial_match_weight=sp * 0.5,
                    azi_valid_mask=visual_azi_valid,
                    elev_valid_mask=visual_elev_valid,
                )
            )
            lv_conf = confidence_loss(
                sem_v_keep["confidence"],
                n_events[visual_keep],
                self.n_slots,
                v_mi,
                conf_positive_only_mask=(
                    visual_conf_positive_only_mask[visual_keep]
                    if visual_conf_positive_only_mask is not None
                    else None
                ),
                spatial_valid_matched=v_svm,
            )
        else:
            lv_sem = lv_azi = lv_elev = lv_dist = lv_conf = torch.tensor(
                0.0, device=dev
            )

        # Text losses (if text_out available)
        lt_sem = torch.tensor(0.0, device=dev)
        lt_azi = torch.tensor(0.0, device=dev)
        if text_out is not None:
            lt_sem = text_semantic_loss(text_out["sem_emb"], text_embs, source_mask)
            sphere_slots = sphere_keep.unsqueeze(1).expand_as(source_mask)
            text_azi_valid = (
                source_mask & (~sphere_slots) if disable_sphere_abs_azi else None
            )
            text_elev_valid = (
                source_mask & (~sphere_slots) if disable_sphere_abs_elev else None
            )
            lt_azi, lt_elev, lt_dist = text_spatial_loss(
                text_out["azi_logits"],
                text_out["elev_logits"],
                text_out["dist_logits"],
                azi,
                elev,
                dist_,
                source_mask,
                azi_valid_mask=text_azi_valid,
                elev_valid_mask=text_elev_valid,
            )
        else:
            lt_elev = lt_dist = torch.tensor(0.0, device=dev)

        # --- (2) A↔V cross-modal ---
        l_clip_av = torch.tensor(0.0, device=dev)
        l_slot_av = torch.tensor(0.0, device=dev)
        l_batch_av = torch.tensor(0.0, device=dev)
        l_dup_av = torch.tensor(0.0, device=dev)
        if av_keep.any():
            sem_a_av = _slice_modal_outputs(sem_a, av_keep)
            spa_a_av = _slice_modal_outputs(spa_a, av_keep)
            sem_v_av = _slice_modal_outputs(sem_v, av_keep)
            spa_v_av = _slice_modal_outputs(spa_v, av_keep)
            spatial_av = {k: v[av_keep] for k, v in spatial_labels.items()}
            if av_keep.sum() >= 2:
                l_clip_av = diagonal_contrastive_loss(
                    sem_a_av["clip_emb"], sem_v_av["clip_emb"], self.temp
                )
            l_slot_av, l_batch_av = crossmodal_slot_losses(
                sem_a_av,
                spa_a_av,
                sem_a_av["confidence"],
                sem_v_av,
                spa_v_av,
                sem_v_av["confidence"],
                source_mask[av_keep],
                text_embs[av_keep],
                spatial_av,
                self.temp,
                contrastive_feature=self.contrastive_feature,
            )
            l_dup_av = (
                _av_duplicate_slot_loss(sem_a_av, spa_a_av)
                + _av_duplicate_slot_loss(sem_v_av, spa_v_av)
            ) / 2.0

        # Determine contrastive feature for text cross-modal: use "semantic" in GT
        # mode since GT one-hot spatial dims (14/5/4) don't match model's learned
        # spatial embedding dims, causing shape mismatch in batch combined features.
        txt_cf = self.contrastive_feature if text_out is not None else "semantic"

        # --- (3) A↔T cross-modal ---
        l_clip_at = torch.tensor(0.0, device=dev)
        l_slot_at = torch.tensor(0.0, device=dev)
        l_batch_at = torch.tensor(0.0, device=dev)
        # Clip: audio clip_emb ↔ scene_feat (scene_description)
        if scene_feat is not None and has_scene is not None and clip_at_keep.any():
            valid = has_scene & clip_at_keep
            if valid.sum() >= 2:
                l_clip_at = diagonal_contrastive_loss(
                    sem_a["clip_emb"][valid], scene_feat[valid], self.temp
                )
        # Slot + batch: audio slots ↔ audio-specific GT (AV + audio-only objects)
        if audio_keep.any():
            txt_at = (
                _slice_modal_outputs(text_out, audio_keep)
                if text_out is not None
                else _build_gt_text_out(
                    te_at[audio_keep],
                    {k: v[audio_keep] for k, v in sp_at.items()},
                )
            )
            l_slot_at, l_batch_at = crossmodal_slot_losses_with_text(
                _slice_modal_outputs(sem_a, audio_keep),
                _slice_modal_outputs(spa_a, audio_keep),
                sem_a["confidence"][audio_keep],
                txt_at,
                sm_at[audio_keep],
                te_at[audio_keep],
                {k: v[audio_keep] for k, v in sp_at.items()},
                self.temp,
                contrastive_feature=txt_cf,
                batch_keep=batch_at_keep[audio_keep],
            )

        # --- (4) V↔T cross-modal ---
        l_clip_vt = torch.tensor(0.0, device=dev)
        l_slot_vt = torch.tensor(0.0, device=dev)
        l_batch_vt = torch.tensor(0.0, device=dev)
        # Clip: visual clip_emb ↔ scene_feat (scene_description)
        if scene_feat is not None and has_scene is not None and clip_vt_keep.any():
            valid = has_scene & clip_vt_keep
            if valid.sum() >= 2:
                l_clip_vt = diagonal_contrastive_loss(
                    sem_v["clip_emb"][valid], scene_feat[valid], self.temp
                )
        # Slot + batch: visual slots ↔ visual-specific GT (AV + visual-only objects)
        if visual_keep.any():
            txt_vt = (
                _slice_modal_outputs(text_out, visual_keep)
                if text_out is not None
                else _build_gt_text_out(
                    te_vt[visual_keep],
                    {k: v[visual_keep] for k, v in sp_vt.items()},
                )
            )
            l_slot_vt, l_batch_vt = crossmodal_slot_losses_with_text(
                _slice_modal_outputs(sem_v, visual_keep),
                _slice_modal_outputs(spa_v, visual_keep),
                sem_v["confidence"][visual_keep],
                txt_vt,
                sm_vt[visual_keep],
                te_vt[visual_keep],
                {k: v[visual_keep] for k, v in sp_vt.items()},
                self.temp,
                contrastive_feature=txt_cf,
                batch_keep=batch_vt_keep[visual_keep],
            )

        # --- Total ---
        total = (
            # Per-modal (always active)
            self.w["sem"] * (la_sem + lv_sem)
            + self.w["conf"] * (la_conf + lv_conf)
            + sp * self.w["azi"] * (la_azi + lv_azi)
            + sp * self.w["elev"] * (la_elev + lv_elev)
            + sp * self.w["dist"] * (la_dist + lv_dist)
            + self.w["text_sem"] * lt_sem
            + sp * self.w["text_spa"] * (lt_azi + 0.5 * lt_elev + 0.5 * lt_dist)
            + self.w["dup_av"] * l_dup_av
            # A↔V (curriculum: ramps from xm_av_start)
            + xm_av * self.w["clip_av"] * l_clip_av
            + xm_av * sp * self.w["slot_av"] * l_slot_av
            + xm_av * sp * self.w["batch_av"] * l_batch_av
            # A↔T (curriculum: ramps from xm_txt_start)
            + xm_txt * self.w["clip_at"] * l_clip_at
            + xm_txt * sp * self.w["slot_at"] * l_slot_at
            + xm_txt * sp * self.w["batch_at"] * l_batch_at
            # V↔T (curriculum: ramps from xm_txt_start)
            + xm_txt * self.w["clip_vt"] * l_clip_vt
            + xm_txt * sp * self.w["slot_vt"] * l_slot_vt
            + xm_txt * sp * self.w["batch_vt"] * l_batch_vt
        )

        details = dict(
            a_sem=la_sem,
            a_azi=la_azi,
            a_elev=la_elev,
            a_dist=la_dist,
            a_conf=la_conf,
            v_sem=lv_sem,
            v_azi=lv_azi,
            v_elev=lv_elev,
            v_dist=lv_dist,
            v_conf=lv_conf,
            t_sem=lt_sem,
            t_azi=lt_azi,
            t_elev=lt_elev,
            t_dist=lt_dist,
            dup_av=l_dup_av,
            clip_av=l_clip_av,
            slot_av=l_slot_av,
            batch_av=l_batch_av,
            clip_at=l_clip_at,
            slot_at=l_slot_at,
            batch_at=l_batch_at,
            clip_vt=l_clip_vt,
            slot_vt=l_slot_vt,
            batch_vt=l_batch_vt,
        )
        return total, details

    # ------------------------------------------------------------------
    # A↔V only (no text, backward compat)
    # ------------------------------------------------------------------

    def audio_visual_loss(
        self,
        sem_a,
        spa_a,
        sem_v,
        spa_v,
        text_embs,
        source_mask,
        n_events,
        spatial_labels,
        epoch=0,
    ):
        return self.full_avt_loss(
            sem_a,
            spa_a,
            sem_v,
            spa_v,
            None,
            text_embs,
            source_mask,
            n_events,
            spatial_labels,
            epoch=epoch,
        )

    # ------------------------------------------------------------------
    # Audio-only (RIR / AudioCaps)
    # ------------------------------------------------------------------

    def audio_only_loss(
        self,
        sem_out,
        spa_out,
        text_embs,
        source_mask,
        n_events,
        azi_labels,
        elev_labels,
        dist_labels,
        caption_emb=None,
        conf_positive_only=False,
        elev_scale=1.0,
        dist_scale=1.0,
        spatial_sim_threshold=0.0,
        clip_only=False,
        sem_weight_override=None,
        epoch=0,
    ):
        """Audio-only loss with optional RIR-specific handling.

        Args:
            conf_positive_only: if True, only supervise confidence for high-sim
                matched slots (target=1), ignore all others (for incomplete GT).
            elev_scale: multiplier on elevation CE (0.0 to ban for RIR).
            dist_scale: multiplier on distance CE (0.0 to ban for RIR).
            spatial_sim_threshold: only apply spatial CE when cosine sim > threshold.
        """
        dev = sem_out["slot_emb"].device
        sp = self.spatial_scale(epoch)
        svm = None
        n_spa_valid = 0
        n_spa_total = 0
        if clip_only:
            l_sem = torch.tensor(0.0, device=dev)
            l_azi = torch.tensor(0.0, device=dev)
            l_elev = torch.tensor(0.0, device=dev)
            l_dist = torch.tensor(0.0, device=dev)
            l_conf = torch.tensor(0.0, device=dev)
        else:
            if spa_out is not None:
                l_sem, l_azi, l_elev, l_dist, mi, svm, n_spa_valid, n_spa_total = (
                    semantic_alignment_loss(
                        sem_out["slot_emb"],
                        sem_out["confidence"],
                        text_embs,
                        source_mask,
                        spa_out["azi_logits"],
                        spa_out["elev_logits"],
                        spa_out["dist_logits"],
                        azi_labels,
                        elev_labels,
                        dist_labels,
                        elev_scale=elev_scale,
                        dist_scale=dist_scale,
                        spatial_sim_threshold=spatial_sim_threshold,
                        spatial_match_weight=sp * 0.5,
                    )
                )
            else:
                l_sem, l_azi, l_elev, l_dist, mi, svm, _, _ = semantic_alignment_loss(
                    sem_out["slot_emb"], sem_out["confidence"], text_embs, source_mask
                )
            l_conf = confidence_loss(
                sem_out["confidence"],
                n_events,
                self.n_slots,
                mi,
                conf_positive_only=conf_positive_only,
                spatial_valid_matched=svm,
            )
        l_clip = torch.tensor(0.0, device=dev)
        if caption_emb is not None:
            if sem_out["slot_emb"].shape[0] >= 2:
                l_clip = diagonal_contrastive_loss(
                    sem_out["clip_emb"], caption_emb, self.temp
                )
        sem_w = self.w["sem"] if sem_weight_override is None else sem_weight_override
        total = (
            sem_w * l_sem
            + self.w["conf"] * l_conf
            + sp * self.w["azi"] * l_azi
            + sp * self.w["elev"] * l_elev
            + sp * self.w["dist"] * l_dist
            + self.w["clip_at"] * l_clip
        )
        details = dict(
            a_sem=l_sem,
            a_azi=l_azi,
            a_conf=l_conf,
            a_clip=l_clip,
            n_spa_valid=n_spa_valid,
            n_spa_total=n_spa_total,
        )
        return total, details

    # ------------------------------------------------------------------
    # Visual-only
    # ------------------------------------------------------------------

    def visual_only_loss(
        self,
        sem_out,
        spa_out,
        text_embs,
        source_mask,
        n_events,
        azi_labels,
        elev_labels,
        dist_labels,
        scene_feat=None,
        has_scene=None,
        is_flipped=None,
        dist_reliable=None,
        clip_only_mask=None,
        sem_weight_override=None,
        epoch=0,
    ):
        dev = sem_out["slot_emb"].device
        sp = self.spatial_scale(epoch)
        if clip_only_mask is not None:
            active = ~clip_only_mask.bool()
        else:
            active = torch.ones(
                sem_out["slot_emb"].shape[0], dtype=torch.bool, device=dev
            )
        if active.any():
            sem_active = _slice_modal_outputs(sem_out, active)
            spa_active = _slice_modal_outputs(spa_out, active)
            text_active = text_embs[active]
            mask_active = source_mask[active]
            n_events_active = n_events[active]
            azi_active = azi_labels[active]
            elev_active = elev_labels[active]
            dist_active = dist_labels[active]
            dist_rel_active = (
                dist_reliable[active] if dist_reliable is not None else None
            )
            l_sem, l_azi, l_elev, l_dist, mi, _, _, _ = semantic_alignment_loss(
                sem_active["slot_emb"],
                sem_active["confidence"],
                text_active,
                mask_active,
                spa_active["azi_logits"],
                spa_active["elev_logits"],
                spa_active["dist_logits"],
                azi_active,
                elev_active,
                dist_active,
                dist_reliable=dist_rel_active,
                spatial_match_weight=sp * 0.5,
            )
            l_conf = confidence_loss(
                sem_active["confidence"], n_events_active, self.n_slots, mi
            )
        else:
            l_sem = torch.tensor(0.0, device=dev)
            l_azi = torch.tensor(0.0, device=dev)
            l_elev = torch.tensor(0.0, device=dev)
            l_dist = torch.tensor(0.0, device=dev)
            l_conf = torch.tensor(0.0, device=dev)
        l_clip = torch.tensor(0.0, device=dev)
        if scene_feat is not None and has_scene is not None:
            valid = has_scene & (~is_flipped if is_flipped is not None else has_scene)
            if valid.sum() >= 2:
                l_clip = diagonal_contrastive_loss(
                    sem_out["clip_emb"][valid], scene_feat[valid], self.temp
                )
        sem_w = self.w["sem"] if sem_weight_override is None else sem_weight_override
        total = (
            sem_w * l_sem
            + self.w["conf"] * l_conf
            + sp * self.w["azi"] * l_azi
            + sp * self.w["elev"] * l_elev
            + sp * self.w["dist"] * l_dist
            + self.w["clip_vt"] * l_clip
        )
        return total, dict(
            v_sem=l_sem,
            v_azi=l_azi,
            v_conf=l_conf,
            v_clip=l_clip,
        )

    # ------------------------------------------------------------------
    # Text clause (standalone)
    # ------------------------------------------------------------------

    def text_loss(
        self,
        out,
        target_embs,
        source_mask,
        azi_labels,
        elev_labels,
        dist_labels,
        epoch=0,
    ):
        sp = self.spatial_scale(epoch)
        l_sem = text_semantic_loss(out["sem_emb"], target_embs, source_mask)
        l_azi, l_elev, l_dist = text_spatial_loss(
            out["azi_logits"],
            out["elev_logits"],
            out["dist_logits"],
            azi_labels,
            elev_labels,
            dist_labels,
            source_mask,
        )
        total = self.w["text_sem"] * l_sem + sp * self.w["text_spa"] * (
            l_azi + 0.5 * l_elev + 0.5 * l_dist
        )
        return total, dict(t_sem=l_sem, t_azi=l_azi, t_elev=l_elev, t_dist=l_dist)
