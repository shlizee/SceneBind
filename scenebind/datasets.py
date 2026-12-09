# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Media-free manifests for the four SceneBind paper data sources."""

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .types import SpatialQuery

Split = Literal["train", "val", "test"]
Dataset = Literal["binaural", "sphere360", "audiocaps", "coco"]
SPLITS = ("train", "val", "test")
DATASETS = ("binaural", "sphere360", "audiocaps", "coco")


@dataclass(frozen=True)
class Event:
    event_id: str
    text: str
    modality: Literal["audio_visual", "audio_only", "visual_only"]
    spatial: SpatialQuery | None = None
    cluster_id: str | None = None


@dataclass(frozen=True)
class View:
    yaw: float
    pitch: float
    fov: float
    projection: Literal["equirectangular", "eac"]
    foa_format: str


@dataclass(frozen=True)
class Sample:
    sample_id: str
    dataset: Dataset
    split: Split
    source_id: str
    caption: str
    events: tuple[Event, ...] = ()
    start: float | None = None
    end: float | None = None
    frame_time: float | None = None
    view: View | None = None
    legacy_clip_id: str | None = None

    @property
    def audio_duration(self) -> float | None:
        return {"binaural": 2.0, "sphere360": 2.0, "audiocaps": 10.0}.get(self.dataset)


def load_manifest(
    path, *, split: Split | None = None, dataset: Dataset | None = None,
) -> Iterator[Sample]:
    """Validate JSONL metadata and yield the requested cohort in file order."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if dataset is not None and dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    source = Path(path)
    seen = set()
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sample = _sample(row)
                if sample.sample_id in seen:
                    raise ValueError(f"duplicate sample_id {sample.sample_id!r}")
                seen.add(sample.sample_id)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source}:{line_number}: {exc}") from exc
            if (split is None or sample.split == split) and (
                dataset is None or sample.dataset == dataset
            ):
                yield sample


def _sample(row) -> Sample:
    entries = []
    for event in row.get("events", ()):
        spatial = event.get("spatial")
        entries.append(Event(
            event["event_id"], event["text"], event["modality"],
            SpatialQuery(**spatial) if spatial is not None else None,
            event.get("cluster_id"),
        ))
    record = dict(row)
    record["events"] = tuple(entries)
    if record.get("view") is not None:
        record["view"] = View(**record["view"])
    sample = Sample(**record)
    if sample.dataset not in DATASETS or sample.split not in SPLITS:
        raise ValueError("Unknown dataset or split")
    for field in (sample.sample_id, sample.source_id):
        if not isinstance(field, str) or not field.strip():
            raise ValueError("sample_id and source_id must be nonempty strings")
    if not isinstance(sample.caption, str):
        raise ValueError("caption must be a string")
    for value in (sample.start, sample.end, sample.frame_time):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError("Timestamps must be finite, nonnegative seconds")
    duration = sample.audio_duration
    if duration is not None:
        if sample.start is None or sample.end is None:
            raise ValueError("Audio datasets require start and end")
        if not math.isclose(sample.end - sample.start, duration, abs_tol=0.002):
            raise ValueError(f"{sample.dataset} requires a {duration:g} second source window")
    if sample.view is not None:
        view = sample.view
        if sample.dataset != "sphere360" or view.projection not in ("equirectangular", "eac"):
            raise ValueError("view requires a Sphere360 source and supported projection")
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (view.yaw, view.pitch, view.fov)):
            raise ValueError("View angles must be finite numbers")
        if not -90 <= view.pitch <= 90 or not 0 < view.fov < 180 or not view.foa_format:
            raise ValueError("Invalid Sphere360 pitch, FOV or FOA format")
    event_ids = set()
    for event in sample.events:
        if not isinstance(event.event_id, str) or not event.event_id or event.event_id in event_ids:
            raise ValueError("Event IDs must be nonempty and unique within a sample")
        event_ids.add(event.event_id)
        if not isinstance(event.text, str) or not event.text.strip():
            raise ValueError("Event text must be a nonempty string")
        if event.modality not in ("audio_visual", "audio_only", "visual_only"):
            raise ValueError("Unknown event modality")
        if event.spatial is not None:
            for index, bins in zip(
                (event.spatial.azimuth, event.spatial.elevation, event.spatial.distance),
                (14, 5, 4),
            ):
                if index is not None and index >= bins:
                    raise ValueError("Event label is out of range for the checkpoint")
    return sample
