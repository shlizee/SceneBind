#!/usr/bin/env python3
"""Cross-batch slot-level contrastive losses for Stage 2 fine-tuning.

Collects all Hungarian-matched slot pairs across the mini-batch and computes
symmetric InfoNCE — each slot must find its match among ALL batch slots.
Uses all_gather to pool negatives across GPUs in DDP.

Three functions:
  xbatch_av:  audio sem_emb ↔ visual sem_emb  +  audio azi/elev/dist_emb ↔ visual
  xbatch_at:  audio sem_emb ↔ GT text_embs (semantic-only, text has no 256d spatial)
  xbatch_vt:  visual sem_emb ↔ GT text_embs (semantic-only)
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .matching import hungarian_match_gt

_LOGIT_MAX = 100.0


def _safe_normalize(t, dim=-1):
    t = t.float()
    t = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
    return F.normalize(t, dim=dim)


def _symmetric_infonce(emb_a, emb_b, temp=0.07):
    """Symmetric InfoNCE on aligned pairs. Returns scalar loss."""
    if len(emb_a) < 2:
        return torch.tensor(0.0, device=emb_a.device)
    logits = (emb_a @ emb_b.T / temp).clamp(-_LOGIT_MAX, _LOGIT_MAX)
    labels = torch.arange(len(emb_a), device=emb_a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


# ---------------------------------------------------------------------------
# DDP-safe all_gather with variable-size tensors
# ---------------------------------------------------------------------------


def _gather_variable_size(tensor, dev):
    """Gather tensors of different sizes from all ranks.

    All ranks MUST call this (even with size 0) to avoid DDP hangs.
    Returns the concatenated tensor from all ranks.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    # Step 1: share local count with all ranks
    local_n = torch.tensor([tensor.shape[0]], device=dev, dtype=torch.long)
    all_n = [torch.zeros(1, device=dev, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(all_n, local_n)
    counts = [n.item() for n in all_n]
    max_n = max(counts) if max(counts) > 0 else 1

    # Step 2: pad local tensor to max_n
    D = tensor.shape[1] if tensor.dim() > 1 else 1
    if tensor.shape[0] == 0:
        padded = torch.zeros(max_n, D, device=dev)
    else:
        pad_size = max_n - tensor.shape[0]
        if pad_size > 0:
            padded = torch.cat([tensor, torch.zeros(pad_size, D, device=dev)], dim=0)
        else:
            padded = tensor

    # Step 3: all_gather padded tensors (same size on all ranks)
    gathered = [torch.zeros_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded)

    # Step 4: strip padding and concatenate, keeping local shard's gradients
    parts = []
    for i, (g, c) in enumerate(zip(gathered, counts)):
        if c == 0:
            continue
        if i == rank:
            parts.append(tensor[:c])  # original tensor with gradients
        else:
            parts.append(g[:c].detach())  # no grad for remote shards

    if len(parts) == 0:
        return tensor  # all empty — return as-is
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# A↔V cross-batch slot contrastive
# ---------------------------------------------------------------------------


def xbatch_slot_contrastive_av(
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
):
    """Cross-batch A↔V slot contrastive: sem [1152d] + azi/elev/dist [256d each].

    1. For each sample, Hungarian-match audio and visual slots to GT.
    2. Find co-matched pairs (same GT object matched by both modalities).
    3. Collect ALL co-matched pairs across the batch.
    4. all_gather across GPUs (DDP-safe, handles variable sizes).
    5. Separate InfoNCE on: sem_emb, azi_emb, elev_emb, dist_emb.

    Returns:
        (l_sem, l_azi, l_elev, l_dist) — four scalar losses
    """
    B = sem_a["slot_emb"].shape[0]
    dev = sem_a["slot_emb"].device
    azi_gt = spatial_labels["azi"]
    elev_gt = spatial_labels["elev"]
    dist_gt = spatial_labels["dist"]

    a_sems, v_sems = [], []
    a_azis, v_azis = [], []
    a_elevs, v_elevs = [], []
    a_dists, v_dists = [], []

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

        a_m = {ti.item(): si.item() for si, ti in zip(a_si, a_ti)}
        v_m = {ti.item(): si.item() for si, ti in zip(v_si, v_ti)}
        for t in a_m:
            if t not in v_m:
                continue
            ai, vi_idx = a_m[t], v_m[t]
            a_sems.append(_safe_normalize(sem_a["slot_emb"][b, ai]))
            v_sems.append(_safe_normalize(sem_v["slot_emb"][b, vi_idx]))
            a_azis.append(_safe_normalize(spa_a["azi_emb"][b, ai]))
            v_azis.append(_safe_normalize(spa_v["azi_emb"][b, vi_idx]))
            a_elevs.append(_safe_normalize(spa_a["elev_emb"][b, ai]))
            v_elevs.append(_safe_normalize(spa_v["elev_emb"][b, vi_idx]))
            a_dists.append(_safe_normalize(spa_a["dist_emb"][b, ai]))
            v_dists.append(_safe_normalize(spa_v["dist_emb"][b, vi_idx]))

    zero = torch.tensor(0.0, device=dev)

    # Build local tensors (may be empty on some ranks — that's fine)
    if len(a_sems) > 0:
        a_sem = torch.stack(a_sems)
        v_sem = torch.stack(v_sems)
        a_azi = torch.stack(a_azis)
        v_azi = torch.stack(v_azis)
        a_elev = torch.stack(a_elevs)
        v_elev = torch.stack(v_elevs)
        a_dist = torch.stack(a_dists)
        v_dist = torch.stack(v_dists)
    else:
        sem_dim = sem_a["slot_emb"].shape[-1]
        spa_dim = spa_a["azi_emb"].shape[-1]
        a_sem = torch.zeros(0, sem_dim, device=dev)
        v_sem = torch.zeros(0, sem_dim, device=dev)
        a_azi = torch.zeros(0, spa_dim, device=dev)
        v_azi = torch.zeros(0, spa_dim, device=dev)
        a_elev = torch.zeros(0, spa_dim, device=dev)
        v_elev = torch.zeros(0, spa_dim, device=dev)
        a_dist = torch.zeros(0, spa_dim, device=dev)
        v_dist = torch.zeros(0, spa_dim, device=dev)

    # DDP-safe gather (all ranks participate, even with 0 pairs)
    a_sem = _gather_variable_size(a_sem, dev)
    v_sem = _gather_variable_size(v_sem, dev)
    a_azi = _gather_variable_size(a_azi, dev)
    v_azi = _gather_variable_size(v_azi, dev)
    a_elev = _gather_variable_size(a_elev, dev)
    v_elev = _gather_variable_size(v_elev, dev)
    a_dist = _gather_variable_size(a_dist, dev)
    v_dist = _gather_variable_size(v_dist, dev)

    l_sem = _symmetric_infonce(a_sem, v_sem, temp)
    l_azi = _symmetric_infonce(a_azi, v_azi, temp)
    l_elev = _symmetric_infonce(a_elev, v_elev, temp)
    l_dist = _symmetric_infonce(a_dist, v_dist, temp)

    return l_sem, l_azi, l_elev, l_dist


# ---------------------------------------------------------------------------
# Modality↔Text cross-batch slot contrastive (shared for A↔T and V↔T)
# ---------------------------------------------------------------------------


def xbatch_slot_contrastive_text(
    sem_modal,
    spa_modal,
    conf_modal,
    source_mask,
    target_embs,
    spatial_labels,
    temp=0.07,
):
    """Cross-batch modality↔text slot contrastive: sem_emb only [1152d].

    Text side uses GT text_embs (no 256d spatial embeddings available when
    use_text=false), so only semantic contrastive is computed.

    Used for both A↔T and V↔T by passing the appropriate sem_modal/spa_modal.

    1. For each sample, Hungarian-match DETR slots to GT.
    2. Collect ALL matched (DETR sem_emb, GT text_emb) pairs across batch.
    3. all_gather across GPUs (DDP-safe).
    4. InfoNCE on sem_emb [1152d].

    Returns:
        l_sem — scalar loss
    """
    B = sem_modal["slot_emb"].shape[0]
    dev = sem_modal["slot_emb"].device
    azi_gt = spatial_labels["azi"]
    elev_gt = spatial_labels["elev"]
    dist_gt = spatial_labels["dist"]

    m_sems, t_sems = [], []

    for b in range(B):
        vi = source_mask[b].nonzero(as_tuple=True)[0]
        if len(vi) == 0:
            continue
        vt = target_embs[b, vi]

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

        for si, ti in zip(m_si, m_ti):
            m_sems.append(_safe_normalize(sem_modal["slot_emb"][b, si]))
            t_sems.append(_safe_normalize(target_embs[b, vi[ti]]))

    # Build local tensors (may be empty on some ranks)
    if len(m_sems) > 0:
        m_sem = torch.stack(m_sems)
        t_sem = torch.stack(t_sems)
    else:
        sem_dim = sem_modal["slot_emb"].shape[-1]
        m_sem = torch.zeros(0, sem_dim, device=dev)
        t_sem = torch.zeros(0, sem_dim, device=dev)

    # DDP-safe gather (all ranks participate)
    m_sem = _gather_variable_size(m_sem, dev)
    t_sem = _gather_variable_size(t_sem, dev)

    return _symmetric_infonce(m_sem, t_sem, temp)
