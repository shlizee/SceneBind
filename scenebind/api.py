# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Model-independent SceneBind operations on encoded scenes."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from .matching import active_slots, cosine, match_slots, score_pair, spatial_probability
from .types import AVLocalization, GroundingHit, PairScore, RankedScene, Scene, Slot, SpatialQuery, VideoPairScore


class Encoder(Protocol):
    def encode_audio(self, value, **kwargs) -> Scene: ...
    def encode_image(self, value) -> Scene: ...
    def encode_audiocaps(self, value, **kwargs) -> Scene: ...
    def encode_text(self, text: str) -> Scene: ...


class SceneBind:
    def __init__(self, backend: Encoder):
        self.backend = backend

    @classmethod
    def from_checkpoint(cls, checkpoint, **kwargs):
        """Open a local, trusted checkpoint with explicit upstream dependencies."""
        from .runtime import CheckpointEncoder

        return cls(CheckpointEncoder(checkpoint, **kwargs))

    def encode_audio(self, audio, **kwargs) -> Scene:
        """Encode a stereo audio window using the selected backend."""
        return self.backend.encode_audio(audio, **kwargs)

    def encode_audiocaps(self, audio, **kwargs) -> Scene:
        """Encode the semantic branch for a ten-second AudioCaps clip."""
        return self.backend.encode_audiocaps(audio, **kwargs)

    def encode_image(self, image) -> Scene:
        """Encode one RGB image."""
        return self.backend.encode_image(image)

    def localize_av(
        self, audio, image, *, start_sec: float = 0, sample_rate: int | None = None,
        threshold: float = 0.4,
    ) -> AVLocalization:
        """Localize the sounding region in a frame with a SceneBind checkpoint."""
        localize = getattr(self.backend, "localize_av", None)
        if localize is None:
            raise NotImplementedError("This encoder does not expose visual cross-attention")
        return localize(audio, image, start_sec=start_sec, sample_rate=sample_rate, threshold=threshold)

    def encode_text(
        self, caption: str, *, clauses: Sequence[str | tuple[str, SpatialQuery | None]] = ()
    ) -> Scene:
        """Encode a global caption and optional object clauses with known spatial labels."""
        scene = self.backend.encode_text(caption)
        if not clauses:
            return scene
        slots = []
        for clause in clauses:
            text, target = (clause, None) if isinstance(clause, str) else clause
            encoded = self.backend.encode_text(text)
            slots.append(Slot(encoded.global_embedding, 1.0, target=target))
        return Scene("text", scene.global_embedding, tuple(slots))

    def ground(self, scene: Scene, text: str) -> list[GroundingHit]:
        """Return the paper's best semantic match or an empty list on a miss."""
        slots = active_slots(scene)
        if not slots:
            return []
        embedding = self.encode_text(text).global_embedding
        candidates = [
            (index, slot, cosine(embedding, slot.semantic_embedding))
            for index, slot in slots if slot.spatial != SpatialQuery()
        ]
        if not candidates:
            return []
        index, slot, semantic = max(candidates, key=lambda row: row[1].confidence * row[2])
        if slot.confidence < 0.05 or semantic < 0.5:
            return []
        return [GroundingHit(
            index, slot.spatial, slot.confidence * semantic,
            slot.confidence, slot.semantic_embedding,
        )]

    def perceive(
        self, scene: Scene, spatial: SpatialQuery, *, vocabulary: Sequence[str] = ()
    ) -> list[GroundingHit]:
        """Find slots consistent with a direction and optionally label them by text similarity."""
        if spatial == SpatialQuery():
            raise ValueError("Provide at least one spatial class")
        encode_batch = getattr(self.backend, "encode_text_batch", None)
        encoded = (
            encode_batch(vocabulary) if vocabulary and encode_batch is not None
            else (self.encode_text(label) for label in vocabulary)
        )
        labels = [(label, item.global_embedding) for label, item in zip(vocabulary, encoded)]
        hits = []
        for index, slot in active_slots(scene):
            probability = spatial_probability(slot, spatial)
            if probability is None:
                continue
            label = max(
                labels, key=lambda pair: cosine(slot.semantic_embedding, pair[1])
            )[0] if labels else None
            hits.append(GroundingHit(
                index, slot.spatial, probability * slot.confidence,
                slot.confidence, slot.semantic_embedding, label,
            ))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)

    def label_slots(
        self, scenes: Sequence[Scene], *, vocabulary: Sequence[str], threshold: float = 0.05,
    ) -> list[list[GroundingHit]]:
        """Label each scene's slots above the confidence threshold, in confidence order."""
        from torch import stack
        from torch.nn.functional import normalize

        if not vocabulary:
            raise ValueError("Provide at least one label")
        if not 0 <= threshold <= 1:
            raise ValueError("Confidence threshold must be between zero and one")
        groups = [
            sorted(
                ((index, slot) for index, slot in enumerate(scene.slots) if slot.confidence > threshold),
                key=lambda pair: pair[1].confidence, reverse=True,
            )
            for scene in scenes
        ]
        if not any(groups):
            return [[] for _ in groups]
        batch = getattr(self.backend, "encode_text_batch", None)
        encoded = batch(vocabulary) if batch is not None else [self.encode_text(label) for label in vocabulary]
        label_vectors = normalize(stack([item.global_embedding.float() for item in encoded]))
        results = []
        for group in groups:
            hits = []
            if group:
                vectors = normalize(stack([slot.semantic_embedding.float() for _, slot in group]))
                similarities = (vectors @ label_vectors.to(vectors.device).T).clamp(-1, 1)
                scores, indices = similarities.max(dim=1)
                for (index, slot), score, label in zip(group, scores.tolist(), indices.tolist()):
                    hits.append(GroundingHit(
                        index, slot.spatial, score, slot.confidence, slot.semantic_embedding, vocabulary[label],
                    ))
            results.append(hits)
        return results

    def retrieve(
        self, query: Scene, candidates: Mapping[str, Scene], *,
        rerank: int = 50, limit: int | None = None,
    ) -> list[RankedScene]:
        """Rank globally, then rerank the leading block using paper slot matching."""
        if rerank < 0 or (limit is not None and limit < 0):
            raise ValueError("rerank and limit must be nonnegative")
        ranked = sorted(
            (RankedScene(key, score, score) for key, candidate in candidates.items()
             for score in (cosine(query.global_embedding, candidate.global_embedding),)),
            key=lambda row: row.global_score, reverse=True,
        )
        head = ranked[:rerank]
        if head:
            slots = [match_slots(query, candidates[row.sample_id])[0] for row in head]
            global_scores = _minmax([row.global_score for row in head])
            slot_scores = _minmax(slots)
            rescored = []
            for row, global_score, slot_score, raw_slot_score in zip(
                head, global_scores, slot_scores, slots
            ):
                candidate = candidates[row.sample_id]
                weight = 0.5 if "text" in (query.modality, candidate.modality) else 0.05
                rescored.append(RankedScene(
                    row.sample_id, global_score + weight * slot_score,
                    row.global_score, raw_slot_score,
                ))
            ranked = sorted(rescored, key=lambda row: row.score, reverse=True) + ranked[len(head):]
        return ranked[:limit]

    def retrieve_spatial(
        self, query: SpatialQuery, candidates: Mapping[str, Scene],
    ) -> list[RankedScene]:
        """Rank candidate scenes by maximum confidence-weighted spatial agreement."""
        if query == SpatialQuery():
            raise ValueError("Provide at least one spatial class")
        rows = []
        for key, scene in candidates.items():
            scores = []
            for _, slot in active_slots(scene):
                probability = spatial_probability(slot, query)
                if probability is not None:
                    scores.append(slot.confidence * probability)
            score = max(scores, default=0.0)
            rows.append(RankedScene(key, score, 0.0, score))
        return sorted(rows, key=lambda row: row.score, reverse=True)

    def score_generated(
        self, generated: Mapping, *, caption: str | None = None,
        reference: Mapping | None = None, slot_weight: float = 0.4,
    ) -> dict[str, PairScore]:
        """Score the available generated audio/image/text/reference pairs."""
        def encode_media(media: Mapping, modality: str) -> Scene | None:
            value = media.get(modality)
            if value is None or isinstance(value, Scene):
                return value
            encoder = self.encode_audio if modality == "audio" else self.encode_image
            return encoder(value)

        reference = reference if reference is not None else {}
        audio = encode_media(generated, "audio")
        image = encode_media(generated, "image")
        text = (
            self.encode_text(caption, clauses=(caption,))
            if caption is not None and (audio is not None or image is not None) else None
        )
        pairs = {
            "a_v": (audio, image), "a_t": (audio, text), "v_t": (image, text),
            "a_a": (audio, encode_media(reference, "audio") if audio is not None else None),
            "v_v": (image, encode_media(reference, "image") if image is not None else None),
        }
        return {
            key: score_pair(left, right, slot_weight=slot_weight)
            for key, (left, right) in pairs.items() if left is not None and right is not None
        }


    def score_video(
        self, generated, *, reference=None, caption: str | None = None,
        start_sec: float = 0, slot_weight: float = 0.4,
    ) -> dict[str, VideoPairScore]:
        """Score a two-second video window at 4 fps with optional reference video.

        Audio pairs use the stereo windows. Visual pairs keep the frame with the
        highest combined score. Reference frames use the same clip-relative time.
        Individual reference pairs have the `ref_` prefix. FFmpeg and ffprobe
        are required.
        """
        from .video import score_video

        return score_video(
            self, generated, reference=reference, caption=caption,
            start_sec=start_sec, slot_weight=slot_weight,
        )


def _minmax(scores: list[float]) -> list[float]:
    low, high = min(scores), max(scores)
    return [(score - low) / (high - low) for score in scores] if high > low else [0.0] * len(scores)
