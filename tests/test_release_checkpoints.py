# Test code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest
import torch

from scenebind.checkpoints import RELEASE_FORMAT, file_sha256, restore_release_state
from scenebind.runtime import CheckpointEncoder


class CaptureModel:
    def __init__(self):
        self.audio_model = SimpleNamespace(m2d=torch.nn.Linear(2, 2, bias=False))
        self.keys = set()

    def load_state_dict(self, state, *, strict):
        assert strict
        self.keys = set(state)


def test_release_loads_only_the_verified_external_base(tmp_path):
    base = tmp_path / "base"
    base.write_bytes(b"base data")
    config = {"checkpoint_format": RELEASE_FORMAT, "m2d_base_sha256": file_sha256(base)}
    model = CaptureModel()
    downstream = {"visual_model.weight": torch.zeros(2)}
    restore_release_state(model, downstream, config, base)
    assert model.keys == {"visual_model.weight", "audio_model.m2d.weight"}
    with pytest.raises(ValueError, match="cannot include"):
        restore_release_state(model, {"audio_model.m2d.weight": torch.zeros(2)}, config, base)
    base.write_bytes(b"other contents")
    with pytest.raises(ValueError, match="SHA-256"):
        restore_release_state(model, downstream, config, base)


def test_local_siglip_snapshot_retains_image_and_text_preprocessing(monkeypatch, tmp_path):
    open_clip = pytest.importorskip("open_clip")
    weights = tmp_path / "open_clip_model.safetensors"
    weights.touch()
    (tmp_path / "tokenizer.json").touch()
    model = torch.nn.Identity()
    model.context_length = 64

    def create_model(
        name, *, pretrained, image_mean, image_std, image_interpolation, image_resize_mode,
    ):
        assert name == "ViT-SO400M-16-SigLIP2-256"
        assert pretrained == str(weights)
        assert image_mean == image_std == (0.5, 0.5, 0.5)
        assert image_interpolation == "bicubic"
        assert image_resize_mode == "squash"
        return model, None, object()

    def load_tokenizer(path, *, context_length, clean):
        assert path == str(tmp_path)
        assert context_length == 64
        assert clean == "canonicalize"
        return object()

    monkeypatch.setattr(open_clip, "create_model_and_transforms", create_model)
    monkeypatch.setattr(open_clip.tokenizer, "HFTokenizer", load_tokenizer)
    encoder = CheckpointEncoder.__new__(CheckpointEncoder)
    encoder.siglip_snapshot = tmp_path
    encoder.device = torch.device("cpu")
    assert encoder.siglip[0] is model
