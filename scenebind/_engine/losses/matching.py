#!/usr/bin/env python3
"""Hungarian matching and slot NMS utilities for DETR-style loss computation."""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def hungarian_match_semantic(slot_embs, slot_conf, target_embs):
    """Semantic-only Hungarian match: slots → GT by cosine similarity.

    Args:
        slot_embs:   [N, D] slot embeddings
        slot_conf:   [N] confidence logits (unused, kept for API compat)
        target_embs: [M, D] ground-truth text/target embeddings

    Returns:
        (slot_indices, target_indices) — matched pairs
    """
    M = target_embs.shape[0]
    if M == 0:
        return torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)

    se = F.normalize(slot_embs.float(), dim=-1)
    te = F.normalize(target_embs.float(), dim=-1)
    cost = -(se @ te.T)

    row, col = linear_sum_assignment(cost.detach().cpu().numpy())
    dev = slot_embs.device
    return (
        torch.tensor(row, dtype=torch.long, device=dev),
        torch.tensor(col, dtype=torch.long, device=dev),
    )


def hungarian_match_gt(
    slot_embs,
    slot_conf,
    target_embs,
    azi_logits=None,
    elev_logits=None,
    dist_logits=None,
    azi_labels=None,
    elev_labels=None,
    dist_labels=None,
    spatial_weight=0.5,
):
    """Match with optional spatial boost for better alignment when available.

    When any spatial logit/label pairs are provided, uses them in the score.
    Each axis (azi, elev, dist) is included only if both logits and labels
    are non-None. Falls back to semantic + confidence only if no axis qualifies.

    Args:
        spatial_weight: weight for spatial component in matching score.
            Ramped from 0→0.5 during training for curriculum warmup.
    """
    M = target_embs.shape[0]
    if M == 0:
        return torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)

    dev = slot_embs.device
    se = F.normalize(slot_embs.float(), dim=-1)
    te = F.normalize(target_embs.float(), dim=-1)
    sem_score = se @ te.T

    conf_w = torch.sigmoid(slot_conf.float()).unsqueeze(-1)

    spa_parts = []
    if azi_logits is not None and azi_labels is not None:
        spa_parts.append(F.softmax(azi_logits.float(), -1)[:, azi_labels])
    if elev_logits is not None and elev_labels is not None:
        spa_parts.append(F.softmax(elev_logits.float(), -1)[:, elev_labels])
    if dist_logits is not None and dist_labels is not None:
        spa_parts.append(F.softmax(dist_logits.float(), -1)[:, dist_labels])

    if spa_parts and spatial_weight > 0:
        spa = sum(spa_parts) / len(spa_parts)
        sem_w = 1.0 - spatial_weight
        score = (sem_w * sem_score + spatial_weight * spa) * (0.8 + 0.2 * conf_w)
    else:
        score = sem_score * (0.8 + 0.2 * conf_w)

    row, col = linear_sum_assignment((-score).detach().cpu().numpy())
    return (
        torch.tensor(row, dtype=torch.long, device=dev),
        torch.tensor(col, dtype=torch.long, device=dev),
    )


def slot_nms(
    slot_embs,
    slot_conf,
    conf_thresh=0.05,
    sim_thresh=0.7,
    azi_logits=None,
    elev_logits=None,
    dist_logits=None,
    spatial_merge=True,
):
    """Non-Maximum Suppression on slots using semantic (+ optional spatial) similarity.

    When *spatial_merge=True* (default), suppresses a lower-confidence slot only
    if it is both semantically similar AND at the same predicted spatial location.
    When *spatial_merge=False*, suppresses on semantic similarity alone — even if
    two slots predict different locations, the lower-confidence duplicate is removed.

    Returns:
        kept: 1-D LongTensor of surviving slot indices, sorted by confidence desc
    """
    dev = slot_embs.device
    conf_sig = torch.sigmoid(slot_conf.float())
    cand = (conf_sig > conf_thresh).nonzero(as_tuple=True)[0]

    if len(cand) == 0:
        return conf_sig.argmax(dim=0, keepdim=True)

    order = conf_sig[cand].argsort(descending=True)
    cand = cand[order]

    embs = F.normalize(slot_embs[cand].float(), dim=-1)
    sem_sim = embs @ embs.T

    has_spa = all(x is not None for x in [azi_logits, elev_logits, dist_logits])
    if has_spa and spatial_merge:
        p_azi = azi_logits[cand].argmax(-1)
        p_elev = elev_logits[cand].argmax(-1)
        p_dist = dist_logits[cand].argmax(-1)

    kept, suppressed = [], set()
    for i in range(len(cand)):
        if i in suppressed:
            continue
        kept.append(cand[i].item())
        for j in range(i + 1, len(cand)):
            if j in suppressed or sem_sim[i, j] <= sim_thresh:
                continue
            if has_spa and spatial_merge:
                same_loc = (
                    p_azi[i] == p_azi[j]
                    and p_elev[i] == p_elev[j]
                    and p_dist[i] == p_dist[j]
                )
                if same_loc:
                    suppressed.add(j)
            else:
                suppressed.add(j)

    return torch.tensor(kept, dtype=torch.long, device=dev)
