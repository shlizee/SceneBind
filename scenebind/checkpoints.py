# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Checkpoint formats and integrity checks."""

from functools import lru_cache
import hashlib
from pathlib import Path

RELEASE_FORMAT = "scenebind-weights-v1"
M2D_PREFIX = "audio_model.m2d."
LEGACY_UNUSED = (
    "audio_model.seldnet.encoder.middle_linear.",
    "audio_model.seldnet.encoder.gru.",
)


@lru_cache(maxsize=8)
def _sha256(path, size, modified_ns):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return _sha256(path, stat.st_size, stat.st_mtime_ns)


def restore_release_state(model, state, config, m2d_weights):
    """Strictly restore SceneBind tensors with the separately loaded M2D base."""
    version = config.get("checkpoint_format")
    if version is None:
        model.load_state_dict(state, strict=True)
        return
    if version != RELEASE_FORMAT:
        raise ValueError(f"Unsupported checkpoint format: {version}")
    if file_sha256(m2d_weights) != config.get("m2d_base_sha256"):
        raise ValueError("M2D base weights do not match the checkpoint's required SHA-256")
    if any(key.startswith(M2D_PREFIX) for key in state):
        raise ValueError("A SceneBind-only checkpoint cannot include M2D tensors")
    frozen = {M2D_PREFIX + key: value for key, value in model.audio_model.m2d.state_dict().items()}
    model.load_state_dict({**state, **frozen}, strict=True)
