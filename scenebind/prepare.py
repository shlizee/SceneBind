# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare local media acquired through the original providers."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from .datasets import Sample


def prepare_sample(
    sample: Sample, source, output_dir, *, ffmpeg: str = "ffmpeg",
    frame_index: int | None = None, audio_source=None, historical_binaural: bool = False,
) -> dict[str, Path]:
    """Prepare one sample from local media and return its audio/image paths."""
    source = Path(source).expanduser().resolve(strict=True)
    audio_source = Path(audio_source).expanduser().resolve(strict=True) if audio_source else source
    if not source.is_file() or not audio_source.is_file():
        raise ValueError("source must be a local media file")
    root = Path(output_dir)
    if sample.dataset == "sphere360":
        raise NotImplementedError("Provide local prepared Sphere360 media from the pinned FOA renderer")
    if sample.dataset == "coco":
        return {"image": source}
    if sample.dataset not in ("audiocaps", "binaural"):
        raise ValueError(f"Unknown dataset: {sample.dataset}")
    if sample.start is None or sample.end is None:
        raise ValueError("Source start and end are required")
    if sample.dataset == "binaural" and sample.frame_time is None and frame_index is None:
        raise ValueError("Binaural preparation requires a frame time or historical frame index")
    if frame_index is not None and (type(frame_index) is not int or not 0 <= frame_index < 6):
        raise ValueError("Historical frame index must be an integer from 0 through 5")

    if historical_binaural and (frame_index is None or sample.dataset != "binaural"):
        raise ValueError("Historical Binaural encoding requires a Binaural frame index")

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        staging = Path(temp)
        audio = staging / "audio.wav"
        args = [ffmpeg, "-nostdin", "-v", "error"]
        window = ["-ss", str(sample.start), "-t", str(sample.end - sample.start)]
        if historical_binaural:
            args.extend([*window, "-i", str(audio_source), "-ar", "48000", "-c:a", "pcm_s16le"])
        else:
            args.extend(["-i", str(audio_source), *window, "-c:a", "pcm_f32le"])
        args.extend(["-map", "0:a:0", "-vn"])
        if sample.dataset == "audiocaps":
            args.extend(["-ac", "1", "-ar", "16000"])
        subprocess.run([*args, str(audio)], check=True)
        info = sf.info(audio)
        if sample.dataset == "binaural" and info.channels != 2:
            raise ValueError("The source must contain the original stereo audio")
        if abs(info.duration - sample.audio_duration) > 0.002:
            raise ValueError(f"Source audio ends before the requested window ({info.duration:g} s)")
        files = {"audio": audio}
        if sample.dataset == "binaural":
            image = staging / "frame.png"
            if frame_index is not None:
                subprocess.run([
                    ffmpeg, "-nostdin", "-v", "error", "-ss", f"{sample.start:.3f}",
                    "-i", str(source), "-t", "2.0", "-map", "0:v:0", "-vf", "fps=3.0",
                    "-c:v", "png", str(staging / "candidate-%02d.png"),
                ], check=True)
                selected = staging / f"candidate-{frame_index + 1:02d}.png"
                if not selected.is_file():
                    raise ValueError("Historical extraction did not decode the selected frame")
                if historical_binaural:
                    from PIL import Image

                    image = staging / "frame.jpg"
                    with Image.open(selected) as decoded:
                        decoded.convert("RGB").save(image, quality=95)
                else:
                    selected.rename(image)
            else:
                subprocess.run([
                    ffmpeg, "-nostdin", "-v", "error", "-i", str(source),
                    "-ss", str(sample.frame_time), "-map", "0:v:0",
                    "-frames:v", "1", "-update", "1", str(image),
                ], check=True)
                if not image.is_file():
                    raise ValueError("No frame was decoded at the recorded time")
            files["image"] = image
        for file in files.values():
            file.replace(root / file.name)
    return {modality: root / file.name for modality, file in files.items()}
