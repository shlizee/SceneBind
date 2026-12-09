# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Scene retrieval scoring used by the original benchmark tables."""

from dataclasses import dataclass
from statistics import mean

import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from scenebind.matching import AXES


@dataclass
class PaperSlots:
    embedding: torch.Tensor
    spatial: tuple[torch.Tensor, ...]
    confidence: torch.Tensor
    counts: tuple[int, ...]

    @classmethod
    def from_scenes(cls, scenes):
        scenes = list(scenes)
        slots = [tuple(slot for slot in scene.slots if slot.confidence > 0.05) for scene in scenes]
        counts = tuple(map(len, slots))
        shape = (len(scenes), max(1, max(counts)))
        embedding = torch.zeros(*shape, scenes[0].global_embedding.numel())
        spatial = tuple(torch.zeros(*shape, width) for width in (14, 5, 4))
        confidence = torch.zeros(shape)
        for i, row in enumerate(slots):
            for j, slot in enumerate(row):
                embedding[i, j] = slot.semantic_embedding.float()
                confidence[i, j] = slot.confidence
                for values, (axis, _) in zip(spatial, AXES, strict=True):
                    if slot.target is not None:
                        values[i, j, getattr(slot.target, axis)] = 1.0
                    else:
                        values[i, j] = getattr(slot, axis).float().softmax(dim=0)
        return cls(embedding, spatial, confidence, counts)

    def scores(self, row, candidates, columns, mode):
        count = self.counts[row]
        if count == 0:
            return torch.zeros(len(columns))
        semantic = self.embedding[row, :count] @ candidates.embedding[columns].transpose(1, 2)
        spatial = sum(
            weight * (query[row, :count] @ pool[columns].transpose(1, 2))
            for (_, weight), query, pool in zip(AXES, self.spatial, candidates.spatial, strict=True)
        ) / 4.0
        confidence = self.confidence[row, :count, None] * candidates.confidence[columns, None, :]
        weights = torch.where(confidence > 0, confidence.clamp_min(1e-8).sqrt(), 0)
        score = semantic * spatial
        weighted = score * weights
        if mode == "hungarian":
            sums = []
            for i, column in enumerate(columns.tolist()):
                size = candidates.counts[column]
                q, c = linear_sum_assignment(-weighted[i, :, :size].numpy())
                sums.append(weighted[i, q, c].sum() / weights[i, q, c].sum().clamp_min(1e-8))
            return torch.stack(sums)
        if mode == "weighted_max":
            # The historical batched scorer zero-filled padded candidate slots.
            best = weighted.argmax(dim=-1, keepdim=True)
            weighted = weighted.gather(-1, best)
            weights = weights.gather(-1, best)
        return weighted.sum(dim=(1, 2)) / weights.sum(dim=(1, 2)).clamp_min(1e-8)


def _normalize_row(scores):
    shifted = scores - scores.min()
    span = shifted.max()
    return shifted / span if span >= 1e-8 else torch.zeros_like(scores)


def scene_recall(rows, query_scenes, candidate_scenes, *, fuse, mode, slot_bonus, progress):
    """Rank each ordered pool with the table's slot rule and optional global residual."""
    pool = tuple(dict.fromkeys(key for row in rows for key in row.candidate_ids))
    candidate_index = {key: i for i, key in enumerate(pool)}
    query = PaperSlots.from_scenes(query_scenes[row.query_id] for row in rows)
    candidates = PaperSlots.from_scenes(candidate_scenes[key] for key in pool)
    if fuse:
        query_global = F.normalize(torch.stack([query_scenes[row.query_id].global_embedding for row in rows]))
        pool_global = F.normalize(torch.stack([candidate_scenes[key].global_embedding for key in pool]))
        global_scores = query_global @ pool_global.T
    hits = []
    for i, row in enumerate(progress(rows)):
        columns = torch.tensor([candidate_index[key] for key in row.candidate_ids])
        if fuse:
            clip = global_scores[i, columns]
            shortlist = clip.topk(min(50, len(columns))).indices
            slot_scores = torch.zeros_like(clip)
            slot_scores[shortlist] = query.scores(i, candidates, columns[shortlist], mode)
            score = _normalize_row(clip)
            score[shortlist] += slot_bonus * _normalize_row(slot_scores)[shortlist]
        else:
            score = query.scores(i, candidates, columns, mode)
        best = row.candidate_ids[int(score.argsort(descending=True)[0])]
        hits.append(best in row.positive_ids)
    return mean(hits)
