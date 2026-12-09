# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Local media inputs for the two-second Binaural checkpoint."""

import math
from pathlib import Path

import soundfile as sf
import torch
from torch.nn import functional as F


def binaural_window(value, *, start_sec: float = 0, sample_rate: int | None = None):
    """Select two seconds of stereo, resample to 32 kHz, and right-pad to 10 s."""
    wave = _window(value, start_sec, sample_rate, seconds=2, target_rate=32000, channels=(2,))
    return F.pad(wave, (0, 320000 - wave.shape[-1]))


def audiocaps_window(value, *, start_sec: float = 0, sample_rate: int | None = None):
    """Select a ten-second, 16 kHz mono or stereo window for semantic encoding."""
    wave = _window(value, start_sec, sample_rate, seconds=10, target_rate=16000, channels=(1, 2))
    return F.pad(wave, (0, 160000 - wave.shape[-1]))


def _window(value, start_sec, sample_rate, *, seconds, target_rate, channels):
    if not math.isfinite(start_sec) or start_sec < 0:
        raise ValueError("start_sec must be finite and nonnegative")
    if isinstance(value, torch.Tensor):
        rate = target_rate if sample_rate is None else sample_rate
        if type(rate) is not int or rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if value.ndim != 2 or value.shape[0] not in channels:
            raise ValueError(f"Audio tensors must have shape [channels, samples] with channels in {channels}")
        offset = round(start_sec * rate)
        wave = value[:, offset : offset + seconds * rate].detach().float().cpu()
    else:
        if sample_rate is not None:
            raise ValueError("sample_rate is for tensor input; files use their stored rate")
        with sf.SoundFile(Path(value)) as source:
            rate = source.samplerate
            if source.channels not in channels:
                message = "Binaural audio must have exactly two channels" if channels == (2,) else (
                    "AudioCaps audio must have one or two channels"
                )
                raise ValueError(message)
            offset = round(start_sec * rate)
            if offset >= len(source):
                raise ValueError("Audio start is outside the input")
            source.seek(offset)
            wave = torch.from_numpy(source.read(seconds * rate, dtype="float32", always_2d=True).T)
    if not wave.shape[-1]:
        raise ValueError("Audio start is outside the input")
    if rate != target_rate:
        length = max(1, round(wave.shape[-1] * target_rate / rate))
        wave = F.interpolate(
            wave.unsqueeze(0), size=length, mode="linear", align_corners=False,
        )[0]
    return wave[..., :seconds * target_rate]
