# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Normalize cleared Stage 1 metadata without copying source media."""

from collections.abc import Iterator
import json
from pathlib import Path

import torch

from ._engine.datasets.spatial_bins import azimuth_to_class, elevation_to_class


def audiocaps_rows(cache, *, split: str) -> Iterator[dict]:
    """Read the Stage 1 caption/event mapping from a local text cache."""
    payload = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
    visited = set()
    for index, record in enumerate(payload["samples"]):
        start = float(record["start_time"])
        audio_key = record.get("audio_path") or (record["youtube_id"], start)
        if split != "train" and audio_key in visited:
            continue
        visited.add(audio_key)
        yield {
            "sample_id": f"audiocaps:{split}:{index}",
            "dataset": "audiocaps",
            "split": split,
            "source_id": record["youtube_id"],
            "start": start,
            "end": start + 10,
            "caption": record["caption"],
            "events": [
                {"event_id": str(event), "text": text, "modality": "audio_only"}
                for event, text in enumerate(record["events"])
            ],
        }


def coco_rows(annotations, *, split: str) -> Iterator[dict]:
    """Read canonical COCO source IDs and object labels from SceneBind annotations."""
    for record in json.loads(Path(annotations).read_text(encoding="utf-8")):
        source_id = record.get("image_id")
        if source_id is None:
            filename = record.get("video_path") or record["image_path"]
            source_id = Path(filename).stem
        image_id = str(int(source_id))
        events = []
        for event in record["events"]:
            if event["modality"] not in ("visual_only", "audio_visual"):
                continue
            spatial = {}
            if event.get("azimuth") is not None:
                spatial["azimuth"] = int(azimuth_to_class(float(event["azimuth"])))
            if event.get("elevation") is not None:
                spatial["elevation"] = int(elevation_to_class(float(event["elevation"])))
            events.append({
                "event_id": event["event_id"],
                "text": event.get("semantic_anno") or event.get("object") or event["semantic_tag"],
                "modality": "visual_only",
                "spatial": spatial,
            })
        yield {
            "sample_id": f"coco:{split}:{image_id}",
            "dataset": "coco",
            "split": split,
            "source_id": image_id,
            "caption": record.get("scene_description") or "",
            "events": events,
        }
