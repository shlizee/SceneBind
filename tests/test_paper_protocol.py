# Test code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

import json

import pytest
import torch

from scenebind import Scene, Slot, SpatialQuery
from scripts.paper_scoring import PaperSlots
from scripts.reproduce_paper import SCENE_PREFIX, binaural_protocol


def test_paper_uses_distinct_slot_scoring_rules():
    target = SpatialQuery(0, 0, 0)

    def scene(*embeddings):
        slots = tuple(Slot(torch.tensor(embedding), 1.0, target=target) for embedding in embeddings)
        return Scene("text", slots[0].semantic_embedding, slots)

    query = PaperSlots.from_scenes([scene((1., 0., 0.), (0., 1., 0.))])
    candidates = PaperSlots.from_scenes([
        scene((1., 0., 0.)),
        scene((.6, 0., .8), (0., .6, .8)),
    ])
    columns = torch.arange(2)
    assert query.scores(0, candidates, columns, "hungarian").tolist() == pytest.approx([1., .6])
    assert query.scores(0, candidates, columns, "weighted_max").tolist() == pytest.approx([.5, .6])
    assert query.scores(0, candidates, columns, "weighted_mean").tolist() == pytest.approx([.5, .3])


def test_binaural_uses_last_rows_and_rebuilds_spatial_pool(tmp_path):
    def event(key, label, modality):
        return {
            "event_id": key, "text": f"Event {key}", "modality": modality, "cluster_id": "7",
            "spatial": {"azimuth": label, "elevation": 2, "distance": 1},
        }

    def sample(key, clip, events):
        return {
            "sample_id": key, "legacy_clip_id": clip, "dataset": "binaural", "split": "test",
            "source_id": clip, "caption": f"Clip {clip}", "start": 0, "end": 2, "events": events,
        }

    annotations = tmp_path / "binaural" / "test.jsonl"
    annotations.parent.mkdir()
    rows = [
        sample("first", "duplicate", [event("excluded", 6, "audio_visual")]),
        sample("before", "other", [event("a", 0, "audio_only"), event("b", 1, "audio_visual")]),
        sample("last", "duplicate", [event("c", 0, "audio_only")]),
        *(sample(f"r{i}", f"c{i}", [event(f"e{i}", i, "audio_visual")]) for i in range(2, 5)),
    ]
    annotations.write_text("".join(json.dumps(row) + "\n" for row in rows))
    archive = tmp_path / "evaluation" / "binaural_legacy"
    archive.mkdir(parents=True)
    (archive / f"{SCENE_PREFIX}_av_full_pool_clip_ids.txt").write_text("duplicate\nother\nc2\nc3\nc4\n")

    samples, scene, spatial, ambiguous, text = binaural_protocol(tmp_path)
    assert [row.sample_id for row in samples] == ["before", "last", "r2", "r3", "r4"]
    assert ambiguous == 1
    assert [row.query_id for row in scene["AV"]] == ["before", "r2", "r3", "r4"]
    assert scene["AT"][0].candidate_ids == ("before", "last", "r2", "r3", "r4")
    by_id = {row.query_id: row for row in spatial["audio"]}
    query = "t2a::other::slot1"
    assert text[query] == "Event a"
    assert by_id[query].positive_ids == ("last",)
    assert by_id[query].candidate_ids == ("before", "last", "r2", "r3", "r4")
