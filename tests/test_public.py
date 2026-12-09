# Test code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Checkpoint-free tests for SceneBind's public matching operations."""

import math

import pytest
import soundfile as sf
import torch

from scenebind import Scene, SceneBind, Slot, SpatialQuery
from scenebind.media import binaural_window


RIGHT = (0.0, 8.0)
LEFT = (8.0, 0.0)


def vector(values):
    return torch.tensor(values, dtype=torch.float32)


def slot(semantic=(1.0, 0.0), confidence=0.8, azimuth=RIGHT):
    return Slot(vector(semantic), confidence, vector(azimuth), vector(RIGHT), vector(LEFT))


def scene(modality, embedding=(1.0, 0.0), *slots):
    return Scene(modality, vector(embedding), slots)


class SyntheticBackend:
    """Represent text, audio, and image content with deterministic tensors."""

    def encode_audio(self, value):
        return value

    def encode_image(self, value):
        return value

    def encode_text(self, text):
        semantics = {"bell": (1.0, 0.0), "engine": (0.0, 1.0)}
        return scene("text", semantics[text])


@pytest.fixture
def model():
    return SceneBind(SyntheticBackend())


def test_text_query_returns_confidence_weighted_direction(model):
    item = scene(
        "audio",
        (1.0, 0.0),
        slot(confidence=0.3, azimuth=LEFT),
        slot((0.8, 0.6), confidence=0.8),
    )

    best, *_ = model.ground(item, "bell")

    assert best.slot_index == 1
    assert best.spatial == SpatialQuery(azimuth=1, elevation=1, distance=0)
    assert best.score == pytest.approx(0.64)


@pytest.mark.parametrize(
    ("semantic", "confidence"),
    [((1.0, 0.0), 0.01), ((0.0, 1.0), 0.9)],
)
def test_grounding_rejects_weak_matches(model, semantic, confidence):
    item = scene("image", (1.0, 0.0), slot(semantic, confidence))

    assert model.ground(item, "bell") == []


def test_spatial_query_returns_semantic_label(model):
    item = scene(
        "image",
        (1.0, 0.0),
        slot(confidence=0.9, azimuth=LEFT),
        slot((0.0, 1.0), confidence=0.6),
    )

    best, *_ = model.perceive(item, SpatialQuery(azimuth=1), vocabulary=("bell", "engine"))

    assert best.slot_index == 1
    assert best.label == "engine"
    assert best.spatial.azimuth == 1


def test_label_slots_preserves_indices_and_ranks_each_modality(model):
    audio = scene("audio", (1.0, 0.0), slot(confidence=0.051), slot(confidence=0.05),
                  slot((0.0, 2.0), confidence=0.8))
    image = scene("image", (1.0, 0.0), slot(confidence=0.2))
    empty = scene("image", (1.0, 0.0), slot(confidence=0.01))

    audio_hits, image_hits, empty_hits = model.label_slots((audio, image, empty), vocabulary=("bell", "engine"))

    assert [(hit.slot_index, hit.label) for hit in audio_hits] == [(2, "engine"), (0, "bell")]
    assert audio_hits[0].score == pytest.approx(1)
    assert [(hit.slot_index, hit.label) for hit in image_hits] == [(0, "bell")]
    assert empty_hits == []


def test_spatial_retrieval_uses_slot_probabilities(model):
    right = scene("image", (0.0, 1.0), slot(confidence=0.7))
    left = scene("image", (1.0, 0.0), slot(confidence=0.95, azimuth=LEFT))
    results = model.retrieve_spatial(SpatialQuery(azimuth=1), {"left": left, "right": right})

    assert [result.sample_id for result in results] == ["right", "left"]
    assert results[0].score == pytest.approx(0.7 * float(vector(RIGHT).softmax(dim=0)[1]))


def test_spatial_query_requires_an_axis_and_valid_class(model):
    item = scene("image", (1.0, 0.0), slot())

    with pytest.raises(ValueError, match="at least one"):
        model.perceive(item, SpatialQuery())
    with pytest.raises(ValueError, match="out of bounds"):
        model.perceive(item, SpatialQuery(azimuth=2))


def test_scene_retrieval_reranks_using_slots(model):
    query = scene("audio", (1.0, 0.0), slot())
    globally_first = scene("image", (1.0, 0.0), slot((0.0, 1.0)))
    spatial_match = scene("image", (1.0, 0.0), slot())

    results = model.retrieve(query, {"global": globally_first, "match": spatial_match}, limit=1)

    assert [result.sample_id for result in results] == ["match"]
    assert results[0].global_score == pytest.approx(1.0)
    assert results[0].slot_score > 0.99


def test_paper_match_uses_confidence_when_selecting_candidate_slot(model):
    query = scene("audio", (1.0, 0.0), slot())
    mixed_slots = scene(
        "image",
        (1.0, 0.0),
        slot(confidence=0.1),
        slot((0.8, 0.6), confidence=0.9),
    )

    (match,) = model.retrieve(query, {"pair": mixed_slots})

    # The spatial distribution is shared across slots. The stronger
    # confidence selects the second slot despite its lower semantic cosine.
    distribution = vector(RIGHT).softmax(dim=0)
    same_spatial_score = float(distribution.square().sum())
    assert match.slot_score == pytest.approx(0.8 * same_spatial_score)


def test_retrieval_handles_empty_candidates(model):
    query = scene("text")

    assert model.retrieve(query, {}) == []


def test_text_retrieval_compares_available_spatial_axes(model):
    query = model.encode_text("bell", clauses=(("bell", SpatialQuery(azimuth=0, elevation=1)),))
    wrong = model.encode_text("bell", clauses=(("bell", SpatialQuery(azimuth=1)),))
    right = model.encode_text("bell", clauses=(("bell", SpatialQuery(azimuth=0)),))

    results = model.retrieve(query, {"wrong": wrong, "right": right})

    assert [result.sample_id for result in results] == ["right", "wrong"]
    assert results[0].slot_score == pytest.approx(1.0)
    assert results[1].slot_score == pytest.approx(0.0)


def test_retrieval_preserves_global_score_outside_default_rerank_pool(model):
    query = scene("audio", (1.0, 0.0), slot())
    candidates = {
        str(index): scene("image", (1.0, index / 50), slot((0.0, 1.0)))
        for index in range(50)
    }
    candidates["outside"] = scene("image", (-1.0, 0.0), slot())

    results = model.retrieve(query, candidates)

    assert len(results) == 51
    assert results[-1].sample_id == "outside"
    assert results[-1].score == pytest.approx(-1.0)


def test_generation_scoring_reports_available_pairs_from_content(model):
    audio = scene("audio", (1.0, 0.0), slot())
    image = scene("image", (1.0, 0.0), slot())
    different_audio = scene("audio", (0.0, 1.0), slot((0.0, 1.0)))

    scores = model.score_generated(
        {"audio": audio, "image": image},
        caption="bell",
        reference={"audio": different_audio, "image": image},
    )

    assert set(scores) == {"a_v", "a_t", "v_t", "a_a", "v_v"}
    assert scores["a_a"].global_score == pytest.approx(0.0)
    assert scores["a_a"].slot_score == pytest.approx(0.0)
    assert scores["v_v"].global_score == pytest.approx(1.0)
    assert scores["a_t"].global_score == pytest.approx(1.0)
    assert math.isfinite(scores["v_t"].combined_score)
    assert set(model.score_generated({"audio": audio}, caption="bell")) == {"a_t"}


def test_generation_scoring_selects_on_raw_slot_similarity(model):
    audio = scene("audio", (1.0, 0.0), slot())
    image = scene(
        "image",
        (1.0, 0.0),
        slot(confidence=0.1),
        slot((0.8, 0.6), confidence=0.9),
    )

    scores = model.score_generated({"audio": audio, "image": image})

    # The generation scorer uses cosine over the spatial distributions
    # and selects before applying the confidence weight.
    assert scores["a_v"].slot_score == pytest.approx(1.0)


def test_generation_spatial_score_uses_equal_axis_and_match_weights(model):
    audio = scene(
        "audio", (1.0, 0.0), slot(confidence=0.9), slot((0.0, 1.0), 0.1, LEFT),
    )
    image = scene("image", (1.0, 0.0), slot(), slot((0.0, 1.0)))

    score = model.score_generated({"audio": audio, "image": image})["a_v"]

    left, right = vector(LEFT).softmax(dim=0), vector(RIGHT).softmax(dim=0)
    azimuth_cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
    mismatch = (azimuth_cosine + 2) / 3
    assert score.spatial_score == pytest.approx((1 + mismatch) / 2)
    assert score.slot_score == pytest.approx((3 + mismatch) / 4)


def test_binaural_preparation_keeps_two_channels_and_two_seconds(tmp_path):
    source = torch.zeros(2, 96000)
    source[0, 16000:80000] = 0.25
    source[1, 16000:80000] = -0.5
    path = tmp_path / "synthetic.wav"
    sf.write(path, source.T.numpy(), samplerate=32000, subtype="FLOAT")

    window = binaural_window(path, start_sec=0.5)

    assert window.shape == (2, 320000)
    assert torch.equal(window[:, :64000], source[:, 16000:80000])
    assert torch.count_nonzero(window[:, 64000:]) == 0


def test_binaural_resampling_matches_training_interpolation():
    left = vector((0.0, 1.0)).repeat(48000)
    source = torch.stack((left, 1 - left))

    window = binaural_window(source, sample_rate=48000)

    expected = vector((0.25, 0.25, 0.75, 0.75)).repeat(16000)
    assert torch.equal(window[0, :64000], expected)
    assert torch.equal(window[1, :64000], 1 - expected)
    assert torch.count_nonzero(window[:, 64000:]) == 0


def test_binaural_preparation_rejects_mono_and_outside_start():
    with pytest.raises(ValueError, match="shape"):
        binaural_window(torch.zeros(1, 64000))
    with pytest.raises(ValueError, match="outside"):
        binaural_window(torch.zeros(2, 64000), start_sec=2)


def test_video_score_retains_best_frame_and_reuses_audio(model, monkeypatch):
    from scenebind import video

    audio = scene("audio", (1.0, 0.0), slot())
    wrong = scene("image", (0.0, 1.0), slot((0.0, 1.0)))
    right = scene("image", (1.0, 0.0), slot())

    def decode(path, start, folder):
        assert start == 6
        return ([wrong, right, wrong], audio) if path == "generated" else ([right, right, right], audio)

    monkeypatch.setattr(video, "video_window", decode)
    encoded_audio = []
    monkeypatch.setattr(model.backend, "encode_audio", lambda value: encoded_audio.append(value) or value)
    scores = model.score_video("generated", reference="reference", caption="bell", start_sec=6)

    assert len(encoded_audio) == 2
    assert scores["a_v"].frame_time_sec == scores["v_t"].frame_time_sec == scores["v_v"].frame_time_sec == 6.25
    assert scores["ref_a_v"].frame_time_sec == 6
    assert scores["a_a"].frame_time_sec is None
