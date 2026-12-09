#!/usr/bin/env python3
"""JointLossV2 — extends JointLoss with cross-batch slot contrastive losses.

Stage 2 fine-tuning loss: adds xbatch losses on top of existing JointLoss.
All existing loss computation is delegated to the parent class.
"""

import torch

from .joint import JointLoss
from .xbatch_contrastive import xbatch_slot_contrastive_av, xbatch_slot_contrastive_text


class JointLossV2(JointLoss):
    """JointLoss + cross-batch slot-level contrastive for Stage 2 fine-tuning.

    New losses (all use all_gather across GPUs):
      l_xbatch_av_sem:  audio sem_emb ↔ visual sem_emb  [1152d]
      l_xbatch_av_azi:  audio azi_emb ↔ visual azi_emb  [256d]
      l_xbatch_av_elev: audio elev_emb ↔ visual elev_emb [256d]
      l_xbatch_av_dist: audio dist_emb ↔ visual dist_emb [256d]
      l_xbatch_at_sem:  audio sem_emb ↔ GT text_embs    [1152d]
      l_xbatch_vt_sem:  visual sem_emb ↔ GT text_embs   [1152d]
    """

    def __init__(
        self,
        # xbatch weights (0.0 = off, matching Stage 1 behavior)
        w_xbatch_av=0.0,
        w_xbatch_at=0.0,
        w_xbatch_vt=0.0,
        # Pass everything else to parent
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.w["xbatch_av"] = w_xbatch_av
        self.w["xbatch_at"] = w_xbatch_at
        self.w["xbatch_vt"] = w_xbatch_vt
        # Stage 2: no warmup — all losses active from epoch 0
        self.spatial_warmup_epochs = 0
        self.xm_av_start = 0
        self.xm_txt_start = 0
        self.xm_ramp = 1

    def spatial_scale(self, epoch):
        return 1.0

    def xm_av_scale(self, epoch):
        return 1.0

    def xm_txt_scale(self, epoch):
        return 1.0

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
        # Delegate all existing losses to parent
        total, details = super().full_avt_loss(
            sem_a,
            spa_a,
            sem_v,
            spa_v,
            text_out,
            text_embs,
            source_mask,
            n_events,
            spatial_labels,
            scene_feat=scene_feat,
            has_scene=has_scene,
            epoch=epoch,
            text_embs_audio=text_embs_audio,
            source_mask_audio=source_mask_audio,
            spatial_labels_audio=spatial_labels_audio,
            text_embs_visual=text_embs_visual,
            source_mask_visual=source_mask_visual,
            spatial_labels_visual=spatial_labels_visual,
            audio_active_mask=audio_active_mask,
            visual_active_mask=visual_active_mask,
            av_contrastive_mask=av_contrastive_mask,
            clip_at_enabled_mask=clip_at_enabled_mask,
            clip_vt_enabled_mask=clip_vt_enabled_mask,
            batch_at_enabled_mask=batch_at_enabled_mask,
            batch_vt_enabled_mask=batch_vt_enabled_mask,
            audio_conf_positive_only_mask=audio_conf_positive_only_mask,
            visual_conf_positive_only_mask=visual_conf_positive_only_mask,
            xbatch_av_mask=xbatch_av_mask,
            xbatch_at_mask=xbatch_at_mask,
            xbatch_vt_mask=xbatch_vt_mask,
            sphere_mask=sphere_mask,
            disable_sphere_abs_azi=disable_sphere_abs_azi,
            disable_sphere_abs_elev=disable_sphere_abs_elev,
        )

        dev = sem_a["slot_emb"].device
        xm_av = self.xm_av_scale(epoch)
        xm_txt = self.xm_txt_scale(epoch)
        sphere_keep = (
            sphere_mask.to(dev).bool()
            if sphere_mask is not None
            else torch.zeros(sem_a["slot_emb"].shape[0], dtype=torch.bool, device=dev)
        )

        # --- xbatch A↔V: sem + azi + elev + dist ---
        l_xb_av_sem = torch.tensor(0.0, device=dev)
        l_xb_av_azi = torch.tensor(0.0, device=dev)
        l_xb_av_elev = torch.tensor(0.0, device=dev)
        l_xb_av_dist = torch.tensor(0.0, device=dev)
        xb_keep = (
            xbatch_av_mask.to(dev).bool()
            if xbatch_av_mask is not None
            else (
                av_contrastive_mask.to(dev).bool()
                if av_contrastive_mask is not None
                else torch.ones(
                    sem_a["slot_emb"].shape[0], dtype=torch.bool, device=dev
                )
            )
        )
        if self.w["xbatch_av"] > 0 and xm_av > 0:
            l_xb_av_sem, l_xb_av_azi, l_xb_av_elev, l_xb_av_dist = (
                xbatch_slot_contrastive_av(
                    {k: v[xb_keep] for k, v in sem_a.items()},
                    {k: v[xb_keep] for k, v in spa_a.items()},
                    sem_a["confidence"][xb_keep],
                    {k: v[xb_keep] for k, v in sem_v.items()},
                    {k: v[xb_keep] for k, v in spa_v.items()},
                    sem_v["confidence"][xb_keep],
                    source_mask[xb_keep],
                    text_embs[xb_keep],
                    {k: v[xb_keep] for k, v in spatial_labels.items()},
                    temp=self.temp,
                )
            )
            if disable_sphere_abs_azi:
                xb_azi_keep = xb_keep & (~sphere_keep)
                _, l_xb_av_azi, _, _ = xbatch_slot_contrastive_av(
                    {k: v[xb_azi_keep] for k, v in sem_a.items()},
                    {k: v[xb_azi_keep] for k, v in spa_a.items()},
                    sem_a["confidence"][xb_azi_keep],
                    {k: v[xb_azi_keep] for k, v in sem_v.items()},
                    {k: v[xb_azi_keep] for k, v in spa_v.items()},
                    sem_v["confidence"][xb_azi_keep],
                    source_mask[xb_azi_keep],
                    text_embs[xb_azi_keep],
                    {k: v[xb_azi_keep] for k, v in spatial_labels.items()},
                    temp=self.temp,
                )
            if disable_sphere_abs_elev:
                xb_elev_keep = xb_keep & (~sphere_keep)
                _, _, l_xb_av_elev, _ = xbatch_slot_contrastive_av(
                    {k: v[xb_elev_keep] for k, v in sem_a.items()},
                    {k: v[xb_elev_keep] for k, v in spa_a.items()},
                    sem_a["confidence"][xb_elev_keep],
                    {k: v[xb_elev_keep] for k, v in sem_v.items()},
                    {k: v[xb_elev_keep] for k, v in spa_v.items()},
                    sem_v["confidence"][xb_elev_keep],
                    source_mask[xb_elev_keep],
                    text_embs[xb_elev_keep],
                    {k: v[xb_elev_keep] for k, v in spatial_labels.items()},
                    temp=self.temp,
                )

        # --- xbatch A↔T: sem only ---
        l_xb_at_sem = torch.tensor(0.0, device=dev)
        if self.w["xbatch_at"] > 0 and xm_txt > 0:
            te_at = text_embs_audio if text_embs_audio is not None else text_embs
            sm_at = source_mask_audio if source_mask_audio is not None else source_mask
            sp_at = (
                spatial_labels_audio
                if spatial_labels_audio is not None
                else spatial_labels
            )
            xb_at_keep = (
                xbatch_at_mask.to(dev).bool()
                if xbatch_at_mask is not None
                else torch.ones(
                    sem_a["slot_emb"].shape[0], dtype=torch.bool, device=dev
                )
            )
            l_xb_at_sem = xbatch_slot_contrastive_text(
                {k: v[xb_at_keep] for k, v in sem_a.items()},
                {k: v[xb_at_keep] for k, v in spa_a.items()},
                sem_a["confidence"][xb_at_keep],
                sm_at[xb_at_keep],
                te_at[xb_at_keep],
                {k: v[xb_at_keep] for k, v in sp_at.items()},
                temp=self.temp,
            )

        # --- xbatch V↔T: sem only ---
        l_xb_vt_sem = torch.tensor(0.0, device=dev)
        if self.w["xbatch_vt"] > 0 and xm_txt > 0:
            te_vt = text_embs_visual if text_embs_visual is not None else text_embs
            sm_vt = (
                source_mask_visual if source_mask_visual is not None else source_mask
            )
            sp_vt = (
                spatial_labels_visual
                if spatial_labels_visual is not None
                else spatial_labels
            )
            xb_vt_keep = (
                xbatch_vt_mask.to(dev).bool()
                if xbatch_vt_mask is not None
                else torch.ones(
                    sem_v["slot_emb"].shape[0], dtype=torch.bool, device=dev
                )
            )
            l_xb_vt_sem = xbatch_slot_contrastive_text(
                {k: v[xb_vt_keep] for k, v in sem_v.items()},
                {k: v[xb_vt_keep] for k, v in spa_v.items()},
                sem_v["confidence"][xb_vt_keep],
                sm_vt[xb_vt_keep],
                te_vt[xb_vt_keep],
                {k: v[xb_vt_keep] for k, v in sp_vt.items()},
                temp=self.temp,
            )

        # Add xbatch losses to total
        w_av = self.w["xbatch_av"]
        w_at = self.w["xbatch_at"]
        w_vt = self.w["xbatch_vt"]
        total = total + (
            xm_av * w_av * l_xb_av_sem
            + xm_av * w_av * (l_xb_av_azi + 0.5 * l_xb_av_elev + 0.5 * l_xb_av_dist)
            + xm_txt * w_at * l_xb_at_sem
            + xm_txt * w_vt * l_xb_vt_sem
        )

        # Add to details for TensorBoard logging
        details["xb_av_sem"] = l_xb_av_sem
        details["xb_av_azi"] = l_xb_av_azi
        details["xb_av_elev"] = l_xb_av_elev
        details["xb_av_dist"] = l_xb_av_dist
        details["xb_at_sem"] = l_xb_at_sem
        details["xb_vt_sem"] = l_xb_vt_sem

        return total, details
