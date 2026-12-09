#!/usr/bin/env python3
"""Contrastive loss functions: diagonal (clip-level) and cross-modal slot."""

import torch
import torch.nn.functional as F

from .matching import hungarian_match_gt, slot_nms


def _ensure_2d(t):
    """Ensure tensor is at least 2D (scalar index into slot_emb returns 1D)."""
    return t.unsqueeze(0) if t.dim() == 1 else t


def _safe_normalize(t, dim=-1):
    """F.normalize with NaN/Inf guard — replaces bad vectors with zeros."""
    t = t.float()
    t = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
    return F.normalize(t, dim=dim)


# Logit clamp to prevent overflow before cross_entropy (100 / 0.07 ≈ 1428 max)
_LOGIT_MAX = 100.0


def diagonal_contrastive_loss(emb_a, emb_b, temp=0.07):
    """Symmetric InfoNCE contrastive loss between two aligned embeddings."""
    a = _safe_normalize(emb_a, dim=-1)
    b = _safe_normalize(emb_b, dim=-1)
    logits = (a @ b.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX)
    labels = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def paired_cosine_loss(emb_a, emb_b):
    """Mean paired 1-cosine loss for aligned embeddings, with no negatives."""
    a = _safe_normalize(emb_a, dim=-1)
    b = _safe_normalize(emb_b, dim=-1)
    return (1.0 - (a * b).sum(dim=-1)).mean()


def crossmodal_slot_losses(
    sem_a,
    spa_a,
    conf_a,
    sem_v,
    spa_v,
    conf_v,
    source_mask,
    target_embs,
    spatial_labels,
    temp=0.07,
    conf_thresh=0.05,
    nms_sim=0.85,
    contrastive_feature="hybrid",
):
    """Cross-modal within-sample + batch-level slot contrastive.

    Returns:
        (l_slot_xm, l_batch_slot_xm)
    """
    B = sem_a["slot_emb"].shape[0]
    dev = sem_a["slot_emb"].device

    # Feature builders — idx can be int (scalar) or tensor; _ensure_2d is at module level

    def _combined(sd, sp, b, idx):
        s = _safe_normalize(_ensure_2d(sd["slot_emb"][b, idx]), -1)
        a = _safe_normalize(_ensure_2d(sp["azi_emb"][b, idx]), -1)
        e = _safe_normalize(_ensure_2d(sp["elev_emb"][b, idx]), -1)
        d = _safe_normalize(_ensure_2d(sp["dist_emb"][b, idx]), -1)
        cat = torch.cat([s * 1.7321, a * 1.4142, e, d], -1)
        return _safe_normalize(cat, -1)

    def _sem_only(sd, _sp, b, idx):
        return _safe_normalize(_ensure_2d(sd["slot_emb"][b, idx]), -1)

    if contrastive_feature == "combined":
        _local, _batch = _combined, _combined
    elif contrastive_feature == "semantic":
        _local, _batch = _sem_only, _sem_only
    else:  # hybrid
        _local, _batch = _sem_only, _combined

    total_slot = torch.tensor(0.0, device=dev)
    n_valid = 0
    a_descs, v_descs = [], []
    azi_gt = spatial_labels["azi"]
    elev_gt = spatial_labels["elev"]
    dist_gt = spatial_labels["dist"]

    for b in range(B):
        vi = source_mask[b].nonzero(as_tuple=True)[0]
        if len(vi) == 0:
            continue
        vt = target_embs[b, vi]

        a_si, a_ti = hungarian_match_gt(
            sem_a["slot_emb"][b],
            conf_a[b],
            vt,
            spa_a["azi_logits"][b],
            spa_a["elev_logits"][b],
            spa_a["dist_logits"][b],
            azi_gt[b, vi],
            elev_gt[b, vi],
            dist_gt[b, vi],
        )
        v_si, v_ti = hungarian_match_gt(
            sem_v["slot_emb"][b],
            conf_v[b],
            vt,
            spa_v["azi_logits"][b],
            spa_v["elev_logits"][b],
            spa_v["dist_logits"][b],
            azi_gt[b, vi],
            elev_gt[b, vi],
            dist_gt[b, vi],
        )
        if len(a_si) == 0 or len(v_si) == 0:
            continue

        # Co-matched pairs
        a_m = {ti.item(): si.item() for si, ti in zip(a_si, a_ti)}
        v_m = {ti.item(): si.item() for si, ti in zip(v_si, v_ti)}
        pa, pv = [], []
        for t in a_m:
            if t in v_m:
                pa.append(a_m[t])
                pv.append(v_m[t])
        if not pa:
            continue

        pa_t = torch.tensor(pa, device=dev)
        pv_t = torch.tensor(pv, device=dev)

        # --- (A) Within-sample slot contrastive ---
        fa = _local(sem_a, spa_a, b, pa_t)
        fv = _local(sem_v, spa_v, b, pv_t)

        if len(pa) == 1:
            cos = (fa * fv).sum(-1).clamp(-1.0, 1.0)
            total_slot = total_slot + (1.0 - cos).mean()
        else:
            a_nms = slot_nms(
                sem_a["slot_emb"][b],
                conf_a[b],
                conf_thresh,
                0.9,
                spa_a["azi_logits"][b],
                spa_a["elev_logits"][b],
                spa_a["dist_logits"][b],
            )
            v_nms = slot_nms(
                sem_v["slot_emb"][b],
                conf_v[b],
                conf_thresh,
                0.9,
                spa_v["azi_logits"][b],
                spa_v["elev_logits"][b],
                spa_v["dist_logits"][b],
            )

            all_a = torch.unique(torch.cat([a_nms, pa_t]))
            all_v = torch.unique(torch.cat([v_nms, pv_t]))
            all_af = _local(sem_a, spa_a, b, all_a)
            all_vf = _local(sem_v, spa_v, b, all_v)

            a_map = {idx.item(): pos for pos, idx in enumerate(all_a)}
            v_map = {idx.item(): pos for pos, idx in enumerate(all_v)}
            lab_a2v = torch.tensor([v_map[p] for p in pv], device=dev)
            lab_v2a = torch.tensor([a_map[p] for p in pa], device=dev)

            l_a2v = F.cross_entropy(
                (fa @ all_vf.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX), lab_a2v
            )
            l_v2a = F.cross_entropy(
                (fv @ all_af.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX), lab_v2a
            )
            total_slot = total_slot + (l_a2v + l_v2a) / 2
        n_valid += 1

        # --- (B) Batch aggregate scene descriptors ---
        jc = torch.stack(
            [
                torch.sqrt(torch.sigmoid(conf_a[b, a]) * torch.sigmoid(conf_v[b, v]))
                for a, v in zip(pa, pv)
            ]
        )
        keep = jc > conf_thresh
        if keep.sum() == 0:
            continue
        ki = keep.nonzero(as_tuple=True)[0].tolist()
        fa_b = torch.stack([_batch(sem_a, spa_a, b, pa[k]).squeeze(0) for k in ki])
        fv_b = torch.stack([_batch(sem_v, spa_v, b, pv[k]).squeeze(0) for k in ki])
        w = jc[ki]
        w = w / w.sum().clamp(min=1e-8)
        a_desc = (w.unsqueeze(-1) * fa_b).sum(0)
        v_desc = (w.unsqueeze(-1) * fv_b).sum(0)
        a_descs.append(a_desc / a_desc.norm().clamp(min=1e-8))
        v_descs.append(v_desc / v_desc.norm().clamp(min=1e-8))

    l_slot = total_slot / max(n_valid, 1)

    if len(a_descs) >= 2:
        am = torch.stack(a_descs)
        vm = torch.stack(v_descs)
        logits = (am @ vm.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX)
        labels = torch.arange(len(am), device=dev)
        l_batch = (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        ) / 2
    else:
        l_batch = torch.tensor(0.0, device=dev)

    return l_slot, l_batch


def crossmodal_slot_losses_with_text(
    sem_modal,
    spa_modal,
    conf_modal,
    text_out,
    source_mask,
    target_embs,
    spatial_labels,
    temp=0.07,
    conf_thresh=0.05,
    contrastive_feature="hybrid",
    batch_keep=None,
):
    """Cross-modal slot contrastive between a DETR modality (audio/visual) and text clauses.

    Text clauses have direct 1:1 correspondence with GT objects (no Hungarian needed
    on the text side). The DETR modality uses Hungarian matching to find slots.

    text_out keys: slot_emb (clause_embs), azi_emb, elev_emb, dist_emb, azi_logits, ...

    Returns:
        (l_slot, l_batch) — within-sample and batch-level contrastive losses
    """
    B = sem_modal["slot_emb"].shape[0]
    dev = sem_modal["slot_emb"].device

    def _combined_modal(sd, sp, b, idx):
        s = _safe_normalize(_ensure_2d(sd["slot_emb"][b, idx]), -1)
        a = _safe_normalize(_ensure_2d(sp["azi_emb"][b, idx]), -1)
        e = _safe_normalize(_ensure_2d(sp["elev_emb"][b, idx]), -1)
        d = _safe_normalize(_ensure_2d(sp["dist_emb"][b, idx]), -1)
        cat = torch.cat([s * 1.7321, a * 1.4142, e, d], -1)
        return _safe_normalize(cat, -1)

    def _sem_only_modal(sd, _sp, b, idx):
        return _safe_normalize(_ensure_2d(sd["slot_emb"][b, idx]), -1)

    def _combined_text(tout, b, idx):
        s = _safe_normalize(_ensure_2d(tout["slot_emb"][b, idx]), -1)
        a = _safe_normalize(_ensure_2d(tout["azi_emb"][b, idx]), -1)
        e = _safe_normalize(_ensure_2d(tout["elev_emb"][b, idx]), -1)
        d = _safe_normalize(_ensure_2d(tout["dist_emb"][b, idx]), -1)
        cat = torch.cat([s * 1.7321, a * 1.4142, e, d], -1)
        return _safe_normalize(cat, -1)

    def _sem_only_text(tout, b, idx):
        return _safe_normalize(_ensure_2d(tout["slot_emb"][b, idx]), -1)

    if contrastive_feature == "combined":
        _local_m, _batch_m = _combined_modal, _combined_modal
        _local_t, _batch_t = _combined_text, _combined_text
    elif contrastive_feature == "semantic":
        _local_m, _batch_m = _sem_only_modal, _sem_only_modal
        _local_t, _batch_t = _sem_only_text, _sem_only_text
    else:  # hybrid
        _local_m, _batch_m = _sem_only_modal, _combined_modal
        _local_t, _batch_t = _sem_only_text, _combined_text

    azi_gt = spatial_labels["azi"]
    elev_gt = spatial_labels["elev"]
    dist_gt = spatial_labels["dist"]

    total_slot = torch.tensor(0.0, device=dev)
    n_valid = 0
    m_descs, t_descs = [], []
    if batch_keep is None:
        batch_keep = torch.ones(B, dtype=torch.bool, device=dev)
    else:
        batch_keep = batch_keep.to(dev).bool()

    for b in range(B):
        vi = source_mask[b].nonzero(as_tuple=True)[0]
        if len(vi) == 0:
            continue
        vt = target_embs[b, vi]
        n_gt = len(vi)

        # DETR modality side: Hungarian match slots → GT
        m_si, m_ti = hungarian_match_gt(
            sem_modal["slot_emb"][b],
            conf_modal[b],
            vt,
            spa_modal["azi_logits"][b],
            spa_modal["elev_logits"][b],
            spa_modal["dist_logits"][b],
            azi_gt[b, vi],
            elev_gt[b, vi],
            dist_gt[b, vi],
        )
        if len(m_si) == 0:
            continue

        # Text side: clause i = GT object vi[i], so text_slot_idx = vi[m_ti]
        # m_ti indexes into the valid GT objects, so the corresponding text clause
        # indices are simply m_ti (since clauses are ordered same as GT mask)
        paired_m = m_si.tolist()
        paired_t = m_ti.tolist()  # text clause indices within valid set

        # --- Within-sample slot contrastive ---
        pm_t = torch.tensor(paired_m, device=dev)
        pt_t = vi[torch.tensor(paired_t, device=dev)]  # map back to full slot indices

        fm = _local_m(sem_modal, spa_modal, b, pm_t)
        ft = _local_t(text_out, b, pt_t)

        if len(paired_m) == 1:
            cos = (fm * ft).sum(-1).clamp(-1.0, 1.0)
            total_slot = total_slot + (1.0 - cos).mean()
        else:
            # Use NMS on modal side for hard negatives
            m_nms = slot_nms(
                sem_modal["slot_emb"][b],
                conf_modal[b],
                conf_thresh,
                0.9,
                spa_modal["azi_logits"][b],
                spa_modal["elev_logits"][b],
                spa_modal["dist_logits"][b],
            )
            all_m = torch.unique(torch.cat([m_nms, pm_t]))
            all_mf = _local_m(sem_modal, spa_modal, b, all_m)
            # All valid text clauses as candidates
            all_tf = _local_t(text_out, b, vi)

            m_map = {idx.item(): pos for pos, idx in enumerate(all_m)}
            t_map = {idx.item(): pos for pos, idx in enumerate(vi)}
            lab_m2t = torch.tensor([t_map[vi[p].item()] for p in paired_t], device=dev)
            lab_t2m = torch.tensor([m_map[p] for p in paired_m], device=dev)

            l_m2t = F.cross_entropy(
                (fm @ all_tf.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX), lab_m2t
            )
            l_t2m = F.cross_entropy(
                (ft @ all_mf.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX), lab_t2m
            )
            total_slot = total_slot + (l_m2t + l_t2m) / 2
        n_valid += 1

        # --- Batch aggregate ---
        if not batch_keep[b]:
            continue
        conf_sig = torch.sigmoid(conf_modal[b, pm_t].float())
        keep = conf_sig > conf_thresh
        if keep.sum() == 0:
            continue
        ki = keep.nonzero(as_tuple=True)[0].tolist()
        fm_b = torch.stack(
            [_batch_m(sem_modal, spa_modal, b, paired_m[k]).squeeze(0) for k in ki]
        )
        ft_b = torch.stack(
            [_batch_t(text_out, b, vi[paired_t[k]].item()).squeeze(0) for k in ki]
        )
        w = conf_sig[ki]
        w = w / w.sum().clamp(min=1e-8)
        m_desc = (w.unsqueeze(-1) * fm_b).sum(0)
        t_desc = (w.unsqueeze(-1) * ft_b).sum(0)
        m_descs.append(m_desc / m_desc.norm().clamp(min=1e-8))
        t_descs.append(t_desc / t_desc.norm().clamp(min=1e-8))

    l_slot = total_slot / max(n_valid, 1)

    if len(m_descs) >= 2:
        mm = torch.stack(m_descs)
        tm = torch.stack(t_descs)
        logits = (mm @ tm.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX)
        labels = torch.arange(len(mm), device=dev)
        l_batch = (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        ) / 2
    else:
        l_batch = torch.tensor(0.0, device=dev)

    return l_slot, l_batch
