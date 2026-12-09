#!/usr/bin/env python3
"""Audio loading and tensor utility functions.

Consolidated from finetune_dataset.py and visual_detr_pretrain.py.
"""

import math
import random

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .spatial_bins import TARGET_SAMPLES, TARGET_SR


def load_audio_clip(
    audio_path: str,
    *,
    target_sr: int,
    target_samples: int,
    random_crop: bool,
    stage_prefix: str,
    out_channels: int = 2,
) -> torch.Tensor:
    try:
        info = sf.info(audio_path)
    except Exception as exc:
        return torch.zeros(out_channels, target_samples)

    sr = int(info.samplerate) if info.samplerate else target_sr
    total_frames = int(info.frames) if info.frames else 0
    required_frames = max(1, int(math.ceil(target_samples * sr / target_sr)))
    start_frame = 0
    if random_crop and total_frames > required_frames:
        start_frame = random.randint(0, total_frames - required_frames)

    try:
        data, _ = sf.read(
            audio_path,
            start=start_frame,
            frames=required_frames,
            dtype="float32",
            always_2d=True,
        )
    except Exception as exc:
        return torch.zeros(out_channels, target_samples)

    if not isinstance(data, np.ndarray):
        data = np.asarray(data, dtype=np.float32)

    if data.ndim == 1:
        data = data[:, None]
    if data.shape[1] == 0:
        return torch.zeros(out_channels, target_samples)
    if data.shape[1] == 1 and out_channels == 2:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > out_channels:
        data = data[:, :out_channels]

    waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    if sr != target_sr:
        target_len = int(round(waveform.shape[1] * target_sr / sr))
        waveform = F.interpolate(
            waveform.unsqueeze(0),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).squeeze(0)

    if waveform.shape[1] < target_samples:
        waveform = F.pad(waveform, (0, target_samples - waveform.shape[1]))
    elif waveform.shape[1] > target_samples:
        waveform = waveform[:, :target_samples]
    return waveform


def _load_and_pad_audio(audio_path: str) -> torch.Tensor:
    """Load 2s@48kHz stereo audio → resample to 32kHz → zero-pad to 10s.

    Returns: [2, TARGET_SAMPLES] tensor
    """
    return load_audio_clip(
        audio_path,
        target_sr=TARGET_SR,
        target_samples=TARGET_SAMPLES,
        random_crop=False,
        stage_prefix="av_load_audio",
        out_channels=2,
    )


def load_tensor_mmap(path, weights_only=False):
    try:
        return torch.load(path, weights_only=weights_only, mmap=True)
    except TypeError:
        return torch.load(path, weights_only=weights_only)


def build_or_load_path_index(batch_files, cache_path):
    if cache_path.exists():
        try:
            return torch.load(cache_path, weights_only=False)
        except (EOFError, Exception) as e:
            print(f"Cache corrupted ({e}), rebuilding...")
            cache_path.unlink(missing_ok=True)

    print(f"Indexing {len(batch_files)} visual batch files...")
    path_to_loc = {}
    for batch_idx, batch_file in enumerate(tqdm(batch_files)):
        data = torch.load(batch_file, weights_only=False)
        for idx_in_batch, path in enumerate(data["paths"]):
            path_to_loc[path] = (batch_idx, idx_in_batch)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(path_to_loc, cache_path)
    return path_to_loc
