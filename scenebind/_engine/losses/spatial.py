#!/usr/bin/env python3
"""Spatial losses: semantic alignment, confidence, spatial CE, text branch."""

import torch
import torch.nn.functional as F

from .matching import hungarian_match_gt, hungarian_match_semantic


def gaussian_soft_ce(logits, labels, n_bins, sigma=1.0, wrap=False):
    """Cross-entropy with Gaussian-smoothed soft targets.

    Instead of a hard one-hot target, builds a soft distribution centered on
    the GT bin so that predictions off by one bin receive partial credit while
    predictions far away are still penalised heavily.

    Args:
        logits: [N, n_bins] raw logits
        labels: [N] integer GT bin indices
        n_bins: number of spatial bins
        sigma: Gaussian std in bin units (controls smoothing width)
        wrap: if True, distances wrap around (for circular azimuth)

    Returns:
        scalar loss (mean over N)
    """
    if logits.shape[0] == 0:
        return torch.tensor(0.0, device=logits.device)

    bins = torch.arange(n_bins, device=logits.device).float()
    gt = labels.float().unsqueeze(-1)  # [N, 1]

    if wrap:
        diff = torch.abs(bins.unsqueeze(0) - gt)  # [N, n_bins]
        diff = torch.min(diff, n_bins - diff)
    else:
        diff = torch.abs(bins.unsqueeze(0) - gt)

    soft = torch.exp(-0.5 * (diff / sigma) ** 2)
    soft = soft / soft.sum(dim=-1, keepdim=True)  # normalise to valid distribution

    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft * log_probs).sum(dim=-1).mean()


def semantic_alignment_loss(
    slot_embs,
    slot_conf,
    target_embs,
    source_mask,
    azi_logits=None,
    elev_logits=None,
    dist_logits=None,
    azi_labels=None,
    elev_labels=None,
    dist_labels=None,
    elev_scale=1.0,
    dist_scale=1.0,
    spatial_sim_threshold=0.0,
    dist_reliable=None,
    spatial_match_weight=0.5,
    azi_valid_mask=None,
    elev_valid_mask=None,
    dist_valid_mask=None,
):
    """Slot alignment + spatial CE for one modality.

    Args:
        elev_scale: multiplier on elevation CE (0.0 to completely ban).
        dist_scale: multiplier on distance CE (0.0 to completely ban).
        spatial_sim_threshold: only apply spatial CE to matched slot-GT pairs
            whose cosine similarity exceeds this threshold. Pairs below the
            threshold still contribute semantic loss. Set >0 for noisy-GT data
            (e.g. RIR) so spatial labels only supervise confident semantic matches.

    Returns:
        (sem_loss, azi_loss, elev_loss, dist_loss, matched_indices,
         spatial_valid_matched, n_spatial_valid, n_spatial_total)
        spatial_valid_matched: list[B] of slot indices that passed the sim threshold
            (used by confidence_loss in positive-only mode)
    """
    B = slot_embs.shape[0]
    dev = slot_embs.device
    t_sem = torch.tensor(0.0, device=dev)
    t_azi = torch.tensor(0.0, device=dev)
    t_elev = torch.tensor(0.0, device=dev)
    t_dist = torch.tensor(0.0, device=dev)
    n_m = 0
    matched = [None] * B
    spatial_valid_matched = [None] * B
    n_spatial_valid = 0
    n_spatial_total = 0
    n_azi = 0
    n_elev = 0
    n_dist = 0
    has_spatial = azi_logits is not None

    for b in range(B):
        vi = source_mask[b].nonzero(as_tuple=True)[0]
        if len(vi) == 0:
            continue
        vt = target_embs[b, vi]

        b_azi_ok = azi_valid_mask is None or bool(azi_valid_mask[b].item())
        b_elev_ok = elev_valid_mask is None or bool(elev_valid_mask[b].item())
        b_dist_ok = dist_reliable is None or dist_reliable[b]
        b_dist_ok = b_dist_ok and (
            dist_valid_mask is None or bool(dist_valid_mask[b].item())
        )

        if has_spatial:
            si, ti = hungarian_match_gt(
                slot_embs[b],
                slot_conf[b],
                vt,
                azi_logits[b],
                elev_logits[b],
                dist_logits[b],
                azi_labels[b, vi],
                elev_labels[b, vi],
                dist_labels[b, vi],
                spatial_weight=spatial_match_weight,
            )
        else:
            si, ti = hungarian_match_semantic(slot_embs[b], slot_conf[b], vt)

        if len(si) == 0:
            continue

        matched[b] = si
        ms = F.normalize(slot_embs[b, si].float(), dim=-1)
        mt = F.normalize(vt[ti].float(), dim=-1)
        cos_sim = (ms * mt).sum(-1)
        t_sem = t_sem + (1 - cos_sim).mean()

        if has_spatial:
            n_spatial_total += len(si)
            if spatial_sim_threshold > 0:
                sv = cos_sim > spatial_sim_threshold
                n_spatial_valid += sv.sum().item()
                spatial_valid_matched[b] = si[sv] if sv.any() else None
                if sv.any():
                    if b_azi_ok:
                        t_azi = t_azi + gaussian_soft_ce(
                            azi_logits[b, si[sv]],
                            azi_labels[b, vi[ti[sv]]],
                            n_bins=azi_logits.shape[-1],
                            sigma=1.0,
                            wrap=True,
                        )
                        n_azi += 1
                    if elev_scale > 0 and b_elev_ok:
                        t_elev = t_elev + elev_scale * gaussian_soft_ce(
                            elev_logits[b, si[sv]],
                            elev_labels[b, vi[ti[sv]]],
                            n_bins=elev_logits.shape[-1],
                            sigma=0.5,
                            wrap=False,
                        )
                        n_elev += 1
                    if dist_scale > 0 and b_dist_ok:
                        t_dist = t_dist + dist_scale * gaussian_soft_ce(
                            dist_logits[b, si[sv]],
                            dist_labels[b, vi[ti[sv]]],
                            n_bins=dist_logits.shape[-1],
                            sigma=0.5,
                            wrap=False,
                        )
                        n_dist += 1
            else:
                n_spatial_valid += len(si)
                spatial_valid_matched[b] = si
                if b_azi_ok:
                    t_azi = t_azi + gaussian_soft_ce(
                        azi_logits[b, si],
                        azi_labels[b, vi[ti]],
                        n_bins=azi_logits.shape[-1],
                        sigma=1.0,
                        wrap=True,
                    )
                    n_azi += 1
                if elev_scale > 0 and b_elev_ok:
                    t_elev = t_elev + elev_scale * gaussian_soft_ce(
                        elev_logits[b, si],
                        elev_labels[b, vi[ti]],
                        n_bins=elev_logits.shape[-1],
                        sigma=0.5,
                        wrap=False,
                    )
                    n_elev += 1
                if dist_scale > 0 and b_dist_ok:
                    t_dist = t_dist + dist_scale * gaussian_soft_ce(
                        dist_logits[b, si],
                        dist_labels[b, vi[ti]],
                        n_bins=dist_logits.shape[-1],
                        sigma=0.5,
                        wrap=False,
                    )
                    n_dist += 1

        n_m += 1

    n = max(n_m, 1)
    return (
        t_sem / n,
        t_azi / max(n_azi, 1),
        t_elev / max(n_elev, 1),
        t_dist / max(n_dist, 1),
        matched,
        spatial_valid_matched,
        n_spatial_valid,
        n_spatial_total,
    )


def confidence_loss(
    slot_conf,
    n_events,
    n_slots,
    matched_indices=None,
    conf_positive_only=False,
    conf_positive_only_mask=None,
    spatial_valid_matched=None,
):
    """BCE confidence loss.

    Default mode: target=1 for matched slots, target=0 for unmatched.

    conf_positive_only mode (for RIR with incomplete GT):
        Only supervise slots that appear in spatial_valid_matched (high-sim
        matches) with target=1. All other slots are ignored — not pushed to
        0 — because GT may be missing real positives.
    """
    B = slot_conf.shape[0]
    dev = slot_conf.device
    total = torch.tensor(0.0, device=dev)
    n_valid = 0

    for b in range(B):
        use_positive_only = conf_positive_only
        if conf_positive_only_mask is not None:
            use_positive_only = bool(conf_positive_only_mask[b].item())

        if use_positive_only:
            sv = (
                spatial_valid_matched[b]
                if spatial_valid_matched is not None
                and spatial_valid_matched[b] is not None
                else None
            )
            if sv is None or len(sv) == 0:
                continue
            mask = torch.zeros(n_slots, device=dev)
            tgt = torch.zeros(n_slots, device=dev)
            mask[sv] = 1.0
            tgt[sv] = 1.0
            bce = F.binary_cross_entropy_with_logits(
                slot_conf[b], tgt, reduction="none"
            )
            total = total + (bce * mask).sum() / mask.sum()
            n_valid += 1
        else:
            tgt = torch.zeros(n_slots, device=dev)
            if (
                matched_indices is not None
                and matched_indices[b] is not None
                and len(matched_indices[b]) > 0
            ):
                tgt[matched_indices[b]] = 1.0
            else:
                n = min(int(n_events[b].item()), n_slots)
                tgt[:n] = 1.0
            total = total + F.binary_cross_entropy_with_logits(slot_conf[b], tgt)
            n_valid += 1

    return total / max(n_valid, 1)


def text_semantic_loss(sem_emb, target_embs, source_mask):
    """Cosine loss between text projected embedding and pure semantic target."""
    valid = source_mask
    if not valid.any():
        return torch.tensor(0.0, device=sem_emb.device)
    cos = (F.normalize(sem_emb.float(), -1) * F.normalize(target_embs.float(), -1)).sum(
        -1
    )
    cos = cos.clamp(-1.0, 1.0)
    return (1 - cos)[valid].mean()


def text_spatial_loss(
    azi_logits,
    elev_logits,
    dist_logits,
    azi_labels,
    elev_labels,
    dist_labels,
    source_mask,
    azi_valid_mask=None,
    elev_valid_mask=None,
    dist_valid_mask=None,
):
    """Gaussian-smoothed spatial loss for text clauses (no hungarian matching needed)."""
    dev = azi_logits.device
    z = torch.tensor(0.0, device=dev)
    valid_azi = azi_valid_mask if azi_valid_mask is not None else source_mask
    valid_elev = elev_valid_mask if elev_valid_mask is not None else source_mask
    valid_dist = dist_valid_mask if dist_valid_mask is not None else source_mask
    l_azi = (
        gaussian_soft_ce(
            azi_logits[valid_azi],
            azi_labels[valid_azi],
            n_bins=azi_logits.shape[-1],
            sigma=1.0,
            wrap=True,
        )
        if valid_azi.any()
        else z.clone()
    )
    l_elev = (
        gaussian_soft_ce(
            elev_logits[valid_elev],
            elev_labels[valid_elev],
            n_bins=elev_logits.shape[-1],
            sigma=0.5,
            wrap=False,
        )
        if valid_elev.any()
        else z.clone()
    )
    l_dist = (
        gaussian_soft_ce(
            dist_logits[valid_dist],
            dist_labels[valid_dist],
            n_bins=dist_logits.shape[-1],
            sigma=0.5,
            wrap=False,
        )
        if valid_dist.any()
        else z.clone()
    )
    return l_azi, l_elev, l_dist
