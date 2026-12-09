#!/usr/bin/env python3
"""Training-time validation. Imports metrics from eval/ package.

Fast — spatial accuracy + clip retrieval only (no slot retrieval / SDA).
For full eval with all metrics, use eval/evaluate.py.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.metrics import retrieval_at_k
from losses.matching import hungarian_match_semantic


def _is_main(rank):
    return rank == 0


def _maybe_adapt(base, x, valid_mask, epoch=10**9):
    if hasattr(base, "adapt_text_features"):
        return base.adapt_text_features(x, valid_mask, epoch=epoch)[0]
    return x


def _prefix_metrics(metrics, prefix):
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


@torch.no_grad()
def validate_av(model, dataloader, device, rank=0):
    """Cross-modal AV: spatial acc + clip/slot retrieval A↔V, T↔A, T↔V."""
    model.eval()
    base = model.module if hasattr(model, "module") else model
    a_corr = {"azi": 0, "elev": 0, "dist": 0}
    v_corr = {"azi": 0, "elev": 0, "dist": 0}
    a_total, v_total = 0, 0
    all_a_clip, all_v_clip, all_t_clip = [], [], []
    all_a_slot, all_v_slot, all_t_slot = [], [], []

    for batch in tqdm(dataloader, desc="Val AV", disable=not _is_main(rank)):
        aw = batch["audio_wav"].to(device)
        vf = batch["vis_features"].to(device)
        te = _maybe_adapt(
            base, batch["text_embs"].to(device), batch["source_mask"].to(device)
        )
        sm = batch["source_mask"].to(device)
        azi_gt, elev_gt, dist_gt = [
            batch[k].to(device) for k in ["azi_labels", "elev_labels", "dist_labels"]
        ]

        sem_a, spa_a, sem_v, spa_v = base(aw, vf, source_sr=32000)
        all_a_clip.append(F.normalize(sem_a["clip_emb"].float(), -1).cpu())
        all_v_clip.append(F.normalize(sem_v["clip_emb"].float(), -1).cpu())

        # Scene-level text embedding (mean of valid event embeddings per sample)
        for b in range(aw.shape[0]):
            vi = sm[b].nonzero(as_tuple=True)[0]
            if len(vi) > 0:
                t_mean = F.normalize(te[b, vi].float().mean(0), dim=-1)
            else:
                t_mean = torch.zeros(te.shape[-1])
            all_t_clip.append(t_mean.cpu())

        for b in range(aw.shape[0]):
            vi = sm[b].nonzero(as_tuple=True)[0]
            if len(vi) == 0:
                continue
            vt = te[b, vi]
            for sem, spa, corr, total_ref, gt_maps in [
                (
                    sem_a,
                    spa_a,
                    a_corr,
                    "a",
                    {"azi": azi_gt, "elev": elev_gt, "dist": dist_gt},
                ),
                (
                    sem_v,
                    spa_v,
                    v_corr,
                    "v",
                    {"azi": azi_gt, "elev": elev_gt, "dist": dist_gt},
                ),
            ]:
                si, ti = hungarian_match_semantic(
                    sem["slot_emb"][b], sem["confidence"][b], vt
                )
                if len(si) > 0:
                    for ax in ["azi", "elev", "dist"]:
                        corr[ax] += (
                            (
                                spa[f"{ax}_logits"][b, si].argmax(-1)
                                == gt_maps[ax][b, vi[ti]]
                            )
                            .sum()
                            .item()
                        )
                    if total_ref == "a":
                        a_total += len(si)
                        all_a_slot.append(
                            F.normalize(sem["slot_emb"][b, si].float(), -1).cpu()
                        )
                        # Text slot descriptor: GT text embeddings matched to audio slots
                        all_t_slot.append(F.normalize(vt[ti].float(), -1).cpu())
                    else:
                        v_total += len(si)
                        all_v_slot.append(
                            F.normalize(sem["slot_emb"][b, si].float(), -1).cpu()
                        )

    m = {}
    at, vt_ = max(a_total, 1), max(v_total, 1)
    for ax in ["azi", "elev", "dist"]:
        m[f"a_{ax}_acc"] = a_corr[ax] / at
        m[f"v_{ax}_acc"] = v_corr[ax] / vt_

    # Clip-level retrieval A↔V
    if all_a_clip:
        ac = torch.cat(all_a_clip)
        vc = torch.cat(all_v_clip)
        sim = ac @ vc.T
        for p, s in [("a2v", sim), ("v2a", sim.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"{p}_R@{k}"] = v

    # Clip-level retrieval T↔A and T↔V
    if all_t_clip and all_a_clip:
        tc = torch.stack(all_t_clip)
        ac = torch.cat(all_a_clip)
        vc = torch.cat(all_v_clip)
        sim_ta = tc @ ac.T
        for p, s in [("t2a", sim_ta), ("a2t", sim_ta.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"clip_{p}_R@{k}"] = v
        sim_tv = tc @ vc.T
        for p, s in [("t2v", sim_tv), ("v2t", sim_tv.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"clip_{p}_R@{k}"] = v

    # Slot-level retrieval A↔V, T↔A, T↔V (matched slots pooled per sample)
    if all_a_slot and all_v_slot and len(all_a_slot) == len(all_v_slot):
        a_descs = torch.stack([F.normalize(s.mean(0), dim=-1) for s in all_a_slot])
        v_descs = torch.stack([F.normalize(s.mean(0), dim=-1) for s in all_v_slot])
        # Slot A↔V
        sim = a_descs @ v_descs.T
        for p, s in [("slot_a2v", sim), ("slot_v2a", sim.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"{p}_R@{k}"] = v
        # Slot T↔A and T↔V
        if all_t_slot and len(all_t_slot) == len(all_a_slot):
            t_descs = torch.stack([F.normalize(s.mean(0), dim=-1) for s in all_t_slot])
            sim_ta = t_descs @ a_descs.T
            for p, s in [("slot_t2a", sim_ta), ("slot_a2t", sim_ta.T)]:
                for k, v in retrieval_at_k(s).items():
                    m[f"{p}_R@{k}"] = v
            sim_tv = t_descs @ v_descs.T
            for p, s in [("slot_t2v", sim_tv), ("slot_v2t", sim_tv.T)]:
                for k, v in retrieval_at_k(s).items():
                    m[f"{p}_R@{k}"] = v

    return m


@torch.no_grad()
def _validate_audio_generic(model, dataloader, device, rank, prefix, desc):
    """Generic audio-only validation: spatial acc + clip & slot T↔A retrieval.

    Works with both RIR-format batches (n_sources, source_mask) and
    AV-format batches (n_events, source_mask). The prefix controls metric key names.
    """
    model.eval()
    base = model.module if hasattr(model, "module") else model
    c = {"azi": 0, "elev": 0, "dist": 0}
    total = 0
    all_a_clip, all_t_clip = [], []
    all_slot_emb, all_slot_text = [], []

    for batch in tqdm(dataloader, desc=desc, disable=not _is_main(rank)):
        aw = batch["audio_wav"].to(device)
        te = _maybe_adapt(
            base, batch["text_embs"].to(device), batch["source_mask"].to(device)
        )
        sm = batch["source_mask"].to(device)
        gts = {ax: batch[f"{ax}_labels"].to(device) for ax in ["azi", "elev", "dist"]}
        sem, spa = (
            base.forward_audio(aw, source_sr=32000)
            if hasattr(base, "forward_audio")
            else base.forward_full(aw, source_sr=32000)
        )

        for b in range(aw.shape[0]):
            vi = sm[b].nonzero(as_tuple=True)[0]
            if len(vi) == 0:
                continue

            a_clip = F.normalize(sem["clip_emb"][b].float(), dim=-1)
            t_clip = F.normalize(te[b, vi].float().mean(0), dim=-1)
            all_a_clip.append(a_clip.cpu())
            all_t_clip.append(t_clip.cpu())

            si, ti = hungarian_match_semantic(
                sem["slot_emb"][b], sem["confidence"][b], te[b, vi]
            )
            if len(si) == 0:
                continue
            for ax in ["azi", "elev", "dist"]:
                c[ax] += (
                    (spa[f"{ax}_logits"][b, si].argmax(-1) == gts[ax][b, vi[ti]])
                    .sum()
                    .item()
                )
            total += len(si)

            matched_slots = F.normalize(sem["slot_emb"][b, si].float(), dim=-1)
            matched_texts = F.normalize(te[b, vi[ti]].float(), dim=-1)
            all_slot_emb.append(matched_slots.cpu())
            all_slot_text.append(matched_texts.cpu())

    n = max(total, 1)
    m = {f"{prefix}_{ax}_acc": c[ax] / n for ax in ["azi", "elev", "dist"]}

    if all_a_clip:
        ac = torch.stack(all_a_clip)
        tc = torch.stack(all_t_clip)
        sim = tc @ ac.T
        for p, s in [("t2a", sim), ("a2t", sim.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"{prefix}_clip_{p}_R@{k}"] = v

    if all_slot_emb:
        se = torch.cat(all_slot_emb)
        st = torch.cat(all_slot_text)
        sim = st @ se.T
        for p, s in [("t2a", sim), ("a2t", sim.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"{prefix}_slot_{p}_R@{k}"] = v

    return m


def validate_audio_rir(model, dataloader, device, rank=0):
    """RIR audio-only validation."""
    return _validate_audio_generic(
        model, dataloader, device, rank, prefix="rir", desc="Val RIR"
    )


def validate_audio_binaural(model, dataloader, device, rank=0):
    """Binaural (data_2sample) audio-only validation."""
    return _validate_audio_generic(
        model, dataloader, device, rank, prefix="bin", desc="Val Bin"
    )


def validate_audio_sphere(model, dataloader, device, rank=0):
    """Sphere360 audio-only validation."""
    return _validate_audio_generic(
        model, dataloader, device, rank, prefix="sph", desc="Val Sph"
    )


@torch.no_grad()
def validate_audiocaps(model, dataloader, device, rank=0):
    """AudioCaps validation: clip & slot T↔A retrieval (semantic only, no spatial)."""
    model.eval()
    base = model.module if hasattr(model, "module") else model
    all_a_clip, all_t_clip = [], []
    all_slot_emb, all_slot_text = [], []

    for batch in tqdm(dataloader, desc="Val AC", disable=not _is_main(rank)):
        aw = batch["audio_wav"].to(device)
        cap = batch["caption_emb"].to(device)
        ev = batch["event_emb"].to(device)
        em = batch["event_mask"].to(device)

        sem = (
            base.forward_audio_semantic_only(aw, source_sr=16000)
            if hasattr(base, "forward_audio_semantic_only")
            else base.forward_semantic_only(aw, source_sr=16000)
        )

        # Clip-level: audio clip_emb vs caption_emb
        a_clips = F.normalize(sem["clip_emb"].float(), dim=-1)
        t_clips = F.normalize(cap.float(), dim=-1)
        all_a_clip.append(a_clips.cpu())
        all_t_clip.append(t_clips.cpu())

        # Slot-level: match predicted slots to GT event embeddings
        for b in range(aw.shape[0]):
            vi = em[b].nonzero(as_tuple=True)[0]
            if len(vi) == 0:
                continue
            si, ti = hungarian_match_semantic(
                sem["slot_emb"][b], sem["confidence"][b], ev[b, vi]
            )
            if len(si) == 0:
                continue
            matched_slots = F.normalize(sem["slot_emb"][b, si].float(), dim=-1)
            matched_texts = F.normalize(ev[b, vi[ti]].float(), dim=-1)
            all_slot_emb.append(matched_slots.cpu())
            all_slot_text.append(matched_texts.cpu())

    m = {}

    # Clip T↔A retrieval
    if all_a_clip:
        ac = torch.cat(all_a_clip)
        tc = torch.cat(all_t_clip)
        sim = tc @ ac.T
        for p, s in [("t2a", sim), ("a2t", sim.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"ac_clip_{p}_R@{k}"] = v

    # Slot T↔A retrieval
    if all_slot_emb:
        se = torch.cat(all_slot_emb)
        st = torch.cat(all_slot_text)
        sim = st @ se.T
        for p, s in [("t2a", sim), ("a2t", sim.T)]:
            for k, v in retrieval_at_k(s).items():
                m[f"ac_slot_{p}_R@{k}"] = v

    return m


@torch.no_grad()
def validate_visual(model, dataloader, device, rank=0):
    model.eval()
    base = model.module if hasattr(model, "module") else model
    c = {"azi": 0, "elev": 0, "dist": 0}
    total = 0
    for batch in tqdm(dataloader, desc="Val Vis", disable=not _is_main(rank)):
        vf = batch["vis_features"].to(device)
        te = _maybe_adapt(
            base, batch["text_embs"].to(device), batch["source_mask"].to(device)
        )
        sm = batch["source_mask"].to(device)
        gts = {ax: batch[f"{ax}_labels"].to(device) for ax in ["azi", "elev", "dist"]}
        sem, spa = base.forward_visual(vf)
        for b in range(vf.shape[0]):
            vi = sm[b].nonzero(as_tuple=True)[0]
            if len(vi) == 0:
                continue
            si, ti = hungarian_match_semantic(
                sem["slot_emb"][b], sem["confidence"][b], te[b, vi]
            )
            if len(si) == 0:
                continue
            for ax in ["azi", "elev", "dist"]:
                c[ax] += (
                    (spa[f"{ax}_logits"][b, si].argmax(-1) == gts[ax][b, vi[ti]])
                    .sum()
                    .item()
                )
            total += len(si)
    n = max(total, 1)
    return {f"vis_{ax}_acc": c[ax] / n for ax in ["azi", "elev", "dist"]}


@torch.no_grad()
def validate_text(model, dataloader, device, rank=0):
    model.eval()
    base = model.module if hasattr(model, "module") else model
    c = {"azi": 0, "elev": 0, "dist": 0}
    total = 0
    sims = []
    for batch in tqdm(dataloader, desc="Val Text", disable=not _is_main(rank)):
        sm = batch["source_mask"].to(device)
        gts = {ax: batch[f"{ax}_labels"].to(device) for ax in ["azi", "elev", "dist"]}
        out = base.forward_text(batch["clause_texts"], sm, device=device)
        if out is None:
            continue
        target = base.text_model.encode_targets(batch["target_texts"], sm, device)
        valid = sm
        if valid.any():
            cos = (
                F.normalize(out["sem_emb"].float(), -1)
                * F.normalize(target.float(), -1)
            ).sum(-1)
            cos = cos.clamp(-1.0, 1.0)
            sims.append(cos[valid].mean().item())
            for ax in ["azi", "elev", "dist"]:
                c[ax] += (
                    (out[f"{ax}_logits"].argmax(-1)[valid] == gts[ax][valid])
                    .sum()
                    .item()
                )
            total += valid.sum().item()
    n = max(total, 1)
    return {f"txt_{ax}_acc": c[ax] / n for ax in ["azi", "elev", "dist"]} | {
        "txt_sem_sim": sum(sims) / len(sims) if sims else 0.0
    }


def run_validation(model, val_dataloaders, device, rank=0):
    """Dispatch validation for all enabled datasets."""
    m = {}
    base = model.module if hasattr(model, "module") else model
    is_joint = hasattr(base, "forward_visual") and hasattr(base, "forward_audio")
    if "av" in val_dataloaders and is_joint:
        m.update(validate_av(model, val_dataloaders["av"], device, rank))
    elif "av" in val_dataloaders and not is_joint:
        m.update(validate_audio_binaural(model, val_dataloaders["av"], device, rank))
    if "av_sphere" in val_dataloaders and is_joint:
        m.update(_prefix_metrics(validate_av(model, val_dataloaders["av_sphere"], device, rank), "sph"))
    if "av_sphere" in val_dataloaders and not is_joint:
        m.update(
            validate_audio_sphere(model, val_dataloaders["av_sphere"], device, rank)
        )
    if "rir" in val_dataloaders:
        m.update(validate_audio_rir(model, val_dataloaders["rir"], device, rank))
    if "audiocaps" in val_dataloaders:
        m.update(validate_audiocaps(model, val_dataloaders["audiocaps"], device, rank))
    if "visual" in val_dataloaders:
        m.update(validate_visual(model, val_dataloaders["visual"], device, rank))
    if "text" in val_dataloaders:
        m.update(validate_text(model, val_dataloaders["text"], device, rank))

    # Unified combined score across all available datasets
    score, weight = 0.0, 0.0
    # AV cross-modal spatial (highest priority)
    if "a_azi_acc" in m:
        score += 0.15 * m["a_azi_acc"]
        weight += 0.15
    if "v_azi_acc" in m:
        score += 0.15 * m["v_azi_acc"]
        weight += 0.15
    # AV clip retrieval
    if "a2v_R@1" in m and "v2a_R@1" in m:
        score += 0.10 * (m["a2v_R@1"] + m["v2a_R@1"]) / 2
        weight += 0.10
    # Clip T↔A retrieval
    if "clip_t2a_R@1" in m and "clip_a2t_R@1" in m:
        score += 0.04 * (m["clip_t2a_R@1"] + m["clip_a2t_R@1"]) / 2
        weight += 0.04
    # Clip T↔V retrieval
    if "clip_t2v_R@1" in m and "clip_v2t_R@1" in m:
        score += 0.04 * (m["clip_t2v_R@1"] + m["clip_v2t_R@1"]) / 2
        weight += 0.04
    # RIR audio-only spatial
    if "rir_azi_acc" in m:
        score += 0.08 * m["rir_azi_acc"]
        weight += 0.08
    # Visual-only spatial
    if "vis_azi_acc" in m:
        score += 0.08 * m["vis_azi_acc"]
        weight += 0.08
    # Text clause spatial + semantic
    if "txt_azi_acc" in m:
        score += 0.06 * m["txt_azi_acc"]
        weight += 0.06
    if "txt_sem_sim" in m:
        score += 0.06 * m["txt_sem_sim"]
        weight += 0.06
    # Elev/dist bonus (average across all present modalities)
    elev_vals = [m[k] for k in m if k.endswith("_elev_acc")]
    dist_vals = [m[k] for k in m if k.endswith("_dist_acc")]
    if elev_vals:
        score += 0.07 * sum(elev_vals) / len(elev_vals)
        weight += 0.07
    if dist_vals:
        score += 0.07 * sum(dist_vals) / len(dist_vals)
        weight += 0.07

    m["combined"] = score / max(weight, 1e-8) if weight > 0 else 0.0
    return m
