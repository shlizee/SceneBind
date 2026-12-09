# Test code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Verify the split manifest and local preparation on synthetic data."""

import json
import shutil
import struct
import subprocess

import numpy as np
import pytest
import soundfile as sf
import torch

from scenebind import Scene, SceneBind
from scenebind.cli import main
from scenebind.datasets import Sample, load_manifest
from scenebind.evaluation import encode_cohort
from scenebind.media import audiocaps_window
from scenebind.prepare import prepare_sample


def write_manifest(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def row(sample_id, dataset, split, **fields):
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "split": split,
        "source_id": f"source-{sample_id}",
        "caption": "Synthetic test",
        **fields,
    }


def test_manifest_preserves_all_paper_data_sources_and_filters_splits(tmp_path):
    path = write_manifest(
        tmp_path / "samples.jsonl",
        row("b", "binaural", "train", start=12.25, end=14.25, frame_time=13.0),
        row("a", "audiocaps", "val", start=0, end=10),
        row("c", "coco", "train", events=[{
            "event_id": "0",
            "text": "bell",
            "modality": "visual_only",
            "spatial": {"azimuth": 4},
        }]),
        row("s", "sphere360", "test", start=20, end=22, view={
            "yaw": -45,
            "pitch": 15,
            "fov": 90,
            "projection": "eac",
            "foa_format": "ambix",
        }),
    )

    binaural, audiocaps, coco, sphere360 = load_manifest(path)

    assert list(load_manifest(path, split="train")) == [binaural, coco]
    assert list(load_manifest(path, split="val")) == [audiocaps]
    assert list(load_manifest(path, split="test", dataset="sphere360")) == [sphere360]
    assert list(load_manifest(path, split="val", dataset="coco")) == []
    assert [sample.audio_duration for sample in (binaural, audiocaps, coco, sphere360)] == [
        2.0, 10.0, None, 2.0,
    ]
    assert coco.events[0].spatial.azimuth == 4
    assert sphere360.view.projection == "eac"


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (row("a", "audiocaps", "train", start=1, end=3), "10 second"),
        (row("b", "binaural", "test", start=0, end=2, frame_time=float("nan")), "finite"),
        (row("b", "binaural", "test", start=0, end=2, image_path="/private/image"), "image_path"),
        (row("s", "sphere360", "test", start=0, end=2, view={
            "yaw": 0, "pitch": 91, "fov": 90, "projection": "equirectangular", "foa_format": "ambix",
        }), "Invalid Sphere360"),
        (row("c", "coco", "val", events=[{
            "event_id": "0", "text": "bell", "modality": "visual_only", "spatial": {"azimuth": 14},
        }]), "out of range"),
    ],
)
def test_manifest_error_identifies_source_line(tmp_path, record, error):
    path = write_manifest(tmp_path / "samples.jsonl", row("ok", "coco", "train"), record)

    with pytest.raises(ValueError, match=f"samples.jsonl:2:.*{error}"):
        list(load_manifest(path))


def test_manifest_rejects_duplicate_sample_ids(tmp_path):
    path = write_manifest(
        tmp_path / "samples.jsonl", row("same", "coco", "train"), row("same", "coco", "val"),
    )

    with pytest.raises(ValueError, match="samples.jsonl:2:.*duplicate"):
        list(load_manifest(path, split="train"))


def test_local_preparation_coco_and_unpinned_sphere360(tmp_path):
    source = tmp_path / "synthetic.ppm"
    source.write_bytes(b"P6\n1 1\n255\n\x00\x00\x00")
    coco = Sample("c", "coco", "val", "source", "")
    sphere360 = Sample("s", "sphere360", "test", "source", "", start=0, end=2)

    assert prepare_sample(coco, source, tmp_path / "coco") == {"image": source}
    with pytest.raises(NotImplementedError, match="FOA renderer"):
        prepare_sample(sphere360, source, tmp_path / "sphere360")
    assert not (tmp_path / "sphere360").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")
def test_local_preparation_extracts_stereo_and_a_frame(tmp_path):
    audio = tmp_path / "synthetic.wav"
    wave = np.zeros((96000, 2), dtype=np.float32)
    wave[8000:72000] = (0.25, -0.5)
    sf.write(audio, wave, samplerate=32000, subtype="FLOAT")
    source = tmp_path / "synthetic.mkv"
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "color=c=green:s=16x16:r=8:d=3", "-i", str(audio), "-c:v", "ffv1",
            "-c:a", "pcm_f32le", "-shortest", str(source),
        ],
        check=True,
    )
    sample = Sample("b", "binaural", "test", "source", "", start=0.25, end=2.25, frame_time=1.25)

    prepared = prepare_sample(sample, source, tmp_path / "binaural")

    assert set(prepared) == {"audio", "image"}
    clip, rate = sf.read(prepared["audio"], dtype="float32")
    assert rate == 32000
    assert clip.shape == (64000, 2)
    np.testing.assert_array_equal(clip, wave[8000:72000])
    header = prepared["image"].read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", header[16:24]) == (16, 16)

    indexed = prepare_sample(sample, source, tmp_path / "indexed", frame_index=3)
    candidates = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", "0.250", "-i", str(source),
        "-t", "2.0", "-vf", "fps=3.0", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ])
    marker = b"\x89PNG\r\n\x1a\n"
    frames = candidates.split(marker)[1:]
    assert len(frames) == 6
    assert indexed["image"].read_bytes() == marker + frames[3]



@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")
def test_local_preparation_resamples_audiocaps_to_mono_ten_seconds(tmp_path):
    source = tmp_path / "synthetic.wav"
    sf.write(source, np.zeros((12 * 24000, 2)), samplerate=24000)
    sample = Sample("a", "audiocaps", "train", "source", "", start=1, end=11)

    prepared = prepare_sample(sample, source, tmp_path / "audiocaps")

    assert set(prepared) == {"audio"}
    info = sf.info(prepared["audio"])
    assert (info.samplerate, info.channels, info.frames) == (16000, 1, 160000)
    assert audiocaps_window(prepared["audio"]).shape == (1, 160000)


def test_audiocaps_cohort_uses_semantic_audio_branch():
    class Backend:
        def encode_audiocaps(self, audio):
            assert audio == "prepared-mono.wav"
            return Scene("audio", torch.tensor([1.0, 0.0]))

    sample = Sample("a", "audiocaps", "val", "source", "", start=0, end=10)
    media = {"a": {"audio": "prepared-mono.wav"}}

    (encoded,) = encode_cohort(SceneBind(Backend()), [sample], media, "audio").values()

    assert encoded.modality == "audio"
    assert encoded.slots == ()


def test_retrieval_cli_encodes_only_rows_in_frozen_pools(tmp_path, monkeypatch, capsys):
    path = write_manifest(
        tmp_path / "samples.jsonl",
        row("first", "binaural", "test", start=0, end=2, caption="bell"),
        row("second", "binaural", "test", start=0, end=2, caption="engine"),
        row("unused", "binaural", "test", start=0, end=2),
    )
    media = tmp_path / "media.json"
    media.write_text(json.dumps({"first": {"audio": "first.wav"}, "second": {"audio": "second.wav"}}))
    pools = tmp_path / "pools.json"
    pools.write_text(json.dumps([{
        "query_id": "first",
        "candidate_ids": ["second", "first"],
        "positive_ids": ["first"],
    }]))

    class Backend:
        def encode_text(self, caption):
            assert caption == "bell"
            return Scene("text", torch.tensor([1.0, 0.0]))

        def encode_audio(self, audio):
            embeddings = {"first.wav": [1.0, 0.0], "second.wav": [0.0, 1.0]}
            return Scene("audio", torch.tensor(embeddings[audio]))

    monkeypatch.setattr(SceneBind, "from_checkpoint", lambda *args, **kwargs: SceneBind(Backend()))

    main([
        "test", str(path), "--task", "retrieval", "--target-modality", "audio",
        "--query-pools", str(pools), "--media-map", str(media), "--checkpoint", "fixture",
        "--m2d-source", "fixture", "--m2d-weights", "fixture", "--siglip-snapshot", "fixture",
    ])

    assert json.loads(capsys.readouterr().out) == {"queries": 1, "recall_at_1": 1.0, "map": 1.0}
