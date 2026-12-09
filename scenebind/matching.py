# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Paper slot matching and generated-content pair scoring."""

import torch
from torch.nn import functional as F

from .types import PairScore, Scene, Slot, SpatialQuery

AXES = (("azimuth", 2), ("elevation", 1), ("distance", 1))


def cosine(left, right) -> float:
    return float(F.cosine_similarity(left.float(), right.to(device=left.device, dtype=torch.float32), dim=0).clamp(-1, 1))


def active_slots(scene: Scene, threshold: float = 0.05) -> list[tuple[int, Slot]]:
    slots = list(enumerate(scene.slots))
    return [pair for pair in slots if pair[1].confidence > threshold] or (
        [max(slots, key=lambda pair: pair[1].confidence)] if slots else []
    )


def spatial_probability(slot: Slot, query: SpatialQuery) -> float | None:
    """Score the requested axes, with double weight on azimuth."""
    scores = []
    for axis, weight in AXES:
        index = getattr(query, axis)
        if index is None:
            continue
        logits = getattr(slot, axis)
        if logits is None:
            if slot.target is None or getattr(slot.target, axis) is None:
                return None
            scores.append((float(index == getattr(slot.target, axis)), weight))
            continue
        if index >= logits.numel():
            raise ValueError(f"{axis} class {index} is out of bounds")
        scores.append((float(logits.float().softmax(dim=0)[index]), weight))
    return sum(score * weight for score, weight in scores) / sum(
        weight for _, weight in scores
    ) if scores else None


def _axis_distributions(slots: list[Slot], axis: str, bins: int, device):
    rows = []
    known = []
    for slot in slots:
        logits = getattr(slot, axis)
        target = getattr(slot.target, axis) if slot.target is not None else None
        if target is not None:
            if target >= bins:
                raise ValueError(f"{axis} class {target} is out of bounds")
            vector = torch.zeros(bins, device=device)
            vector[target] = 1
        elif logits is not None:
            vector = logits.to(device=device, dtype=torch.float32).softmax(dim=0)
        else:
            vector = torch.zeros(bins, device=device)
        rows.append(vector)
        known.append(logits is not None or target is not None)
    return torch.stack(rows), torch.tensor(known, device=device)


def _spatial_matrix(left, right, *, generated: bool, device):
    all_slots = left + right
    weighted = torch.zeros((len(left), len(right)), device=device)
    total = torch.zeros_like(weighted)
    for axis, paper_weight in AXES:
        logits = [getattr(slot, axis) for slot in all_slots if getattr(slot, axis) is not None]
        targets = [getattr(slot.target, axis) for slot in all_slots if slot.target is not None]
        bins = logits[0].numel() if logits else max(
            (target + 1 for target in targets if target is not None), default=0
        )
        if not bins:
            continue
        if any(vector.numel() != bins for vector in logits):
            raise ValueError(f"Incompatible {axis} distributions")
        first, present_left = _axis_distributions(left, axis, bins, device)
        second, present_right = _axis_distributions(right, axis, bins, device)
        if generated:
            first, second = F.normalize(first, dim=1), F.normalize(second, dim=1)
        shared = present_left[:, None] & present_right[None, :]
        weight = 1 if generated else paper_weight
        weighted += (first @ second.T).clamp(0, 1) * weight * shared
        total += weight * shared
    return torch.where(total > 0, weighted / total.clamp_min(1), 1)


def match_slots(left: Scene, right: Scene, *, generated: bool = False) -> tuple[float, float]:
    """Return confidence-weighted best-match scores for the directed pair."""
    queries = [slot for _, slot in active_slots(left)]
    candidates = [slot for _, slot in active_slots(right)]
    if not queries or not candidates:
        return 0.0, 0.0
    device = left.global_embedding.device
    query_embeddings = torch.stack([slot.semantic_embedding.to(device) for slot in queries])
    candidate_embeddings = torch.stack([slot.semantic_embedding.to(device) for slot in candidates])
    semantic = F.normalize(query_embeddings.float(), dim=1) @ F.normalize(
        candidate_embeddings.float(), dim=1
    ).T
    spatial = _spatial_matrix(queries, candidates, generated=generated, device=device)
    raw = semantic.clamp(-1, 1) * spatial
    confidence_left = torch.tensor([slot.confidence for slot in queries], device=device)
    confidence_right = torch.tensor([slot.confidence for slot in candidates], device=device)
    weights = (confidence_left[:, None] * confidence_right[None, :]).sqrt()
    selected = (raw if generated else raw * weights).argmax(dim=1, keepdim=True)
    selected_weights = weights.gather(1, selected)
    denominator = selected_weights.sum()
    if not float(denominator):
        return 0.0, 0.0
    pair_score = (raw.gather(1, selected) * selected_weights).sum() / denominator
    scores = spatial.gather(1, selected)
    spatial_score = scores.mean() if generated else (scores * selected_weights).sum() / denominator
    return float(pair_score), float(spatial_score)


def score_pair(left: Scene, right: Scene, *, slot_weight: float = 0.4) -> PairScore:
    """Score one generated-content pair using the Gen Scorer slot policy."""
    if not 0 <= slot_weight <= 1:
        raise ValueError("slot_weight must be between 0 and 1")
    global_score = cosine(left.global_embedding, right.global_embedding)
    slot_score, spatial_score = match_slots(left, right, generated=True)
    combined = (1 - slot_weight) * global_score + slot_weight * slot_score
    return PairScore(global_score, slot_score, spatial_score, combined)
