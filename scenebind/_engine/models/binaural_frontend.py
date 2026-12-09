# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""STFT and frequency-pooled binaural CNN from SceneBind Appendix C.1."""

import torch
from torch import nn


class BinauralSpectrum(nn.Module):
    def __init__(self, n_fft: int, hop_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, stereo):
        batch, _, samples = stereo.shape
        spectrum = torch.stft(
            stereo.reshape(batch * 2, samples),
            self.n_fft,
            self.hop_length,
            window=self.window,
            return_complex=True,
        ).unflatten(0, (batch, 2))
        # The checkpoint expects L/R magnitude followed by L/R phase.
        return torch.cat((spectrum.abs(), spectrum.angle()), dim=1).transpose(-1, -2)


class BinauralFrontend(nn.Module):
    def __init__(self, n_fft: int = 1024, hop_length: int = 512, channels: int = 64):
        super().__init__()
        self.feature_extractor = BinauralSpectrum(n_fft, hop_length)
        layers = []
        for inputs in (4, channels, channels):
            layers.extend((
                nn.Conv2d(inputs, channels, kernel_size=3, padding=1),
                nn.ReLU(), nn.BatchNorm2d(channels), nn.MaxPool2d((1, 2)),
            ))
        # Preserve the trained CNN parameter names from the research checkpoints.
        self.encoder = nn.Module()
        self.encoder.cnn_block = nn.Sequential(*layers)

    def forward(self, stereo):
        return self.encoder.cnn_block(self.feature_extractor(stereo))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing, unexpected, errors,
    ):
        # Historical checkpoints also stored a pooled recurrent output unused by SceneBind.
        obsolete = ("encoder.middle_linear.", "encoder.gru.")
        for key in list(state_dict):
            if any(key.startswith(prefix + name) for name in obsolete):
                del state_dict[key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing, unexpected, errors,
        )
