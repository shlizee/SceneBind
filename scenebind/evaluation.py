# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Validation/test metrics for encoded paper cohorts and frozen query pools."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean

from .api import SceneBind
from .datasets import Sample
from .types import Scene, SpatialQuery


@dataclass(frozen=True)
class RetrievalQuery:
    query_id: str
    candidate_ids: tuple[str, ...]
    positive_ids: tuple[str, ...]
    spatial: SpatialQuery | None = None


def encode_cohort(
    model: SceneBind, samples: Sequence[Sample], media: Mapping, modality: str, *,
    text_for: str | None = None,
) -> dict[str, Scene]:
    """Encode one modality per sample from a prepared media map."""
    if modality not in ("audio", "image", "text") or text_for not in (None, "audio", "image"):
        raise ValueError("Use audio, image or text; text_for can be audio or image")
    allowed = {
        None: ("audio_visual", "audio_only", "visual_only"),
        "audio": ("audio_visual", "audio_only"),
        "image": ("audio_visual", "visual_only"),
    }
    scenes = {}
    for sample in samples:
        if modality == "text":
            clauses = [
                (event.text, event.spatial) for event in sample.events
                if event.modality in allowed[text_for]
            ]
            scenes[sample.sample_id] = model.encode_text(sample.caption, clauses=clauses)
        else:
            encode = model.encode_audio if modality == "audio" else model.encode_image
            if modality == "audio" and sample.dataset == "audiocaps":
                encode = model.encode_audiocaps
            scenes[sample.sample_id] = encode(media[sample.sample_id][modality])
    return scenes


def evaluate_retrieval(
    model: SceneBind, queries: Sequence[RetrievalQuery],
    query_scenes: Mapping[str, Scene], candidates: Mapping[str, Scene],
) -> dict:
    """Return R@1 and mAP for supplied positive sets and ordered candidate pools."""
    if not queries:
        raise ValueError("At least one retrieval query is required")
    average_precision = []
    hits = 0
    for query in queries:
        pool = {key: candidates[key] for key in query.candidate_ids}
        positives = set(query.positive_ids)
        if len(pool) != len(query.candidate_ids) or not positives or not positives <= pool.keys():
            raise ValueError(f"Invalid candidate pool or positives for {query.query_id}")
        if query.spatial is None:
            ranking = model.retrieve(query_scenes[query.query_id], pool)
        else:
            ranking = model.retrieve_spatial(query.spatial, pool)
        hits += ranking[0].sample_id in positives
        n_matches = 0
        precision_sum = 0.0
        for rank, row in enumerate(ranking, 1):
            if row.sample_id in positives:
                n_matches += 1
                precision_sum += n_matches / rank
        average_precision.append(precision_sum / len(positives))
    return {"queries": len(queries), "recall_at_1": hits / len(queries), "map": mean(average_precision)}


def evaluate_grounding(
    model: SceneBind, samples: Sequence[Sample], scenes: Mapping[str, Scene], *, modality: str,
) -> dict:
    """Measure semantic recall and spatial accuracy on modality-eligible clauses."""
    if modality not in ("audio", "image"):
        raise ValueError("Grounding evaluation requires audio or image")
    eligible = ("audio_visual", "audio_only" if modality == "audio" else "visual_only")
    total = matched = spatial_total = all_correct = sides = side_correct = 0
    counts = {name: [0, 0] for name in ("azimuth", "elevation", "distance")}
    for sample in samples:
        scene = scenes[sample.sample_id]
        for event in sample.events:
            if event.modality not in eligible:
                continue
            total += 1
            axes = [name for name in counts if event.spatial is not None
                    and getattr(event.spatial, name) is not None]
            spatial_total += bool(axes)
            result = model.ground(scene, event.text)
            if not result:
                continue
            matched += 1
            prediction = result[0].spatial
            correctness = [getattr(prediction, axis) == getattr(event.spatial, axis)
                           for axis in axes]
            for axis, correct in zip(axes, correctness):
                counts[axis][0] += correct
                counts[axis][1] += 1
            all_correct += bool(axes) and all(correctness)
            azimuth = scene.slots[result[0].slot_index].azimuth
            target = event.spatial.azimuth if event.spatial is not None else None
            if target not in (None, 0, 7) and azimuth is not None and azimuth.numel() == 14:
                sides += 1
                predicts_left = bool(azimuth[1:7].sum() >= azimuth[8:14].sum())
                side_correct += predicts_left == (target < 7)
    return {
        "targets": total, "matched": matched, "spatial_targets": spatial_total,
        "recall": matched / total if total else None,
        "accuracy": all_correct / spatial_total if spatial_total else None,
        "azimuth_left_right_accuracy": side_correct / sides if sides else None,
        **{f"{axis}_accuracy": correct / seen if seen else None
           for axis, (correct, seen) in counts.items()},
    }
