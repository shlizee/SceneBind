# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Public scene representations and spatial queries."""

from dataclasses import dataclass
import math

from torch import Tensor


@dataclass(frozen=True)
class SpatialQuery:
    """Optional spatial class IDs in the checkpoint's coordinate system."""

    azimuth: int | None = None
    elevation: int | None = None
    distance: int | None = None

    def __post_init__(self):
        for value in (self.azimuth, self.elevation, self.distance):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Spatial class IDs must be nonnegative integers")

    @classmethod
    def from_coordinates(
        cls, *, azimuth_deg: float | None = None, elevation_deg: float | None = None,
        distance_m: float | None = None,
    ) -> "SpatialQuery":
        """Quantize coordinates into the same classes used by learned slots."""
        from ._engine.datasets.spatial_bins import (
            azimuth_to_class, distance_to_class, elevation_to_class,
        )

        axes = (
            (azimuth_deg, -180, 180, azimuth_to_class),
            (elevation_deg, -90, 90, elevation_to_class),
            (distance_m, 0, math.inf, distance_to_class),
        )
        bins = []
        for value, low, high, quantize in axes:
            if value is None:
                bins.append(None)
                continue
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError("Coordinates must be finite and within the spatial axes")
            bins.append(quantize(value))
        return cls(*bins)


@dataclass(frozen=True)
class Slot:
    semantic_embedding: Tensor
    confidence: float
    azimuth: Tensor | None = None
    elevation: Tensor | None = None
    distance: Tensor | None = None
    target: SpatialQuery | None = None

    @property
    def spatial(self) -> SpatialQuery:
        if self.target is not None:
            return self.target
        return SpatialQuery(*(
            int(logits.argmax()) if logits is not None else None
            for logits in (self.azimuth, self.elevation, self.distance)
        ))


@dataclass(frozen=True)
class Scene:
    modality: str
    global_embedding: Tensor
    slots: tuple[Slot, ...] = ()


@dataclass(frozen=True)
class GroundingHit:
    slot_index: int
    spatial: SpatialQuery
    score: float
    confidence: float
    semantic_embedding: Tensor
    label: str | None = None


@dataclass(frozen=True)
class RankedScene:
    sample_id: str
    score: float
    global_score: float
    slot_score: float | None = None


@dataclass(frozen=True)
class PairScore:
    global_score: float
    slot_score: float
    spatial_score: float
    combined_score: float


@dataclass(frozen=True)
class VideoPairScore:
    """A pair score and the winning frame time for visual comparisons."""

    score: PairScore
    frame_time_sec: float | None


@dataclass(frozen=True)
class AVLocalization:
    """CPU heatmap and sounding-region mask at the input image resolution."""

    heatmap: Tensor
    mask: Tensor
    audio_slot_index: int
    visual_slot_index: int
