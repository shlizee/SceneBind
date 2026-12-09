# Test code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

import json

import pytest
import torch

from scenebind import Scene, SceneBind, Slot, SpatialQuery
from scenebind.cli import main
from scenebind.datasets import Event, Sample, load_manifest
from scenebind.evaluation import RetrievalQuery, evaluate_grounding, evaluate_retrieval
from scenebind.training import TrainingInputs, training_command


def test_paper_training_commands(tmp_path):
    inputs = TrainingInputs(
        "binaural", "metadata", "features", "exclusions", "m2d",
        "checkpoint-30.pth", "alignment.pt", str(tmp_path), "AudioCaps", "COCO",
    )
    stage1 = training_command(inputs, stage=1)
    stage2 = training_command(inputs, stage=2)

    def value(command, name):
        return command[command.index(name) + 1]

    assert value(stage1, "--batch_size") == "128"
    assert value(stage2, "--batch_size") == "64"
    assert value(stage1, "--epochs") == value(stage2, "--epochs") == "30"
    assert "--load_ckpt" not in stage1
    assert value(stage2, "--load_ckpt") == str(tmp_path / "stage1/latest.pt")
    assert "--audiocaps_dir" in stage1 and "--coco_dir" in stage1
    assert "--audiocaps_dir" not in stage2 and "--coco_dir" not in stage2
    with pytest.raises(ValueError, match="divisible"):
        training_command(inputs, stage=1, devices=3)


def test_retrieval_and_grounding_metrics():
    correct = torch.tensor([1.0, 0.0])
    other = torch.tensor([0.0, 1.0])

    class Encoder:
        def encode_text(self, text):
            return Scene("text", correct if text == "target" else other)

    model = SceneBind(Encoder())
    slot = Slot(correct, 0.95, torch.arange(14, 0, -1, dtype=torch.float), torch.ones(5))
    audio = Scene("audio", correct, (slot,))
    distractor = Scene("audio", other)
    pool = RetrievalQuery("q", ("b", "a"), ("a",))
    assert evaluate_retrieval(
        model, [pool], {"q": model.encode_text("target")}, {"a": audio, "b": distractor},
    ) == {"queries": 1, "recall_at_1": 1.0, "map": 1.0}

    sample = Sample("a", "binaural", "test", "source", "sound", (
        Event("1", "target", "audio_only", SpatialQuery(azimuth=0)),
        Event("2", "absent", "audio_visual", SpatialQuery(azimuth=5)),
        Event("3", "image", "visual_only", SpatialQuery(azimuth=2)),
    ))
    scores = evaluate_grounding(model, [sample], {"a": audio}, modality="audio")
    assert scores["targets"] == 2 and scores["matched"] == 1
    assert scores["recall"] == scores["accuracy"] == 0.5
    assert scores["azimuth_accuracy"] == 1


def test_export_data_allowlist(tmp_path):
    cache = tmp_path / "audiocaps.pt"
    first = {
        "youtube_id": "source", "start_time": 42, "caption": "a bell",
        "events": ["bell"], "audio_path": "/example/raw.wav",
    }
    torch.save({"samples": [first, dict(first, caption="a second caption")]}, cache)
    jsonl = tmp_path / "audiocaps.jsonl"
    main(["export-data", "audiocaps", "val", str(cache), str(jsonl)])
    sample, = load_manifest(jsonl, split="val")
    assert (sample.source_id, sample.start, sample.end) == ("source", 42, 52)
    assert sample.events[0].text == "bell"
    assert "/example/" not in jsonl.read_text()

    source = tmp_path / "coco.json"
    source.write_text(json.dumps([{
        "video_path": "/example/000000000123.jpg", "image_id": 123,
        "scene_description": "a box",
        "events": [{"event_id": "box", "semantic_anno": "box", "modality": "visual_only",
                    "azimuth": 0, "elevation": 0, "distance_meters": 3}],
    }]))
    jsonl = tmp_path / "coco.jsonl"
    main(["export-data", "coco", "train", str(source), str(jsonl)])
    sample, = load_manifest(jsonl, dataset="coco")
    assert sample.source_id == "123"
    assert sample.events[0].spatial == SpatialQuery(azimuth=7, elevation=2)
    assert "/example/" not in jsonl.read_text()


def test_coordinate_query_uses_checkpoint_edges():
    assert SpatialQuery.from_coordinates(
        azimuth_deg=-45, elevation_deg=-10, distance_m=5,
    ) == SpatialQuery(azimuth=5, elevation=2, distance=2)
    assert SpatialQuery.from_coordinates(azimuth_deg=180).azimuth == 0
    with pytest.raises(ValueError, match="within"):
        SpatialQuery.from_coordinates(elevation_deg=100)
