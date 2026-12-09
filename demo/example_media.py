# Demo code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Generate the hosted demo's illustrations, sounds, and videos at startup."""

import json
from pathlib import Path
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw


RATE = 32000
SAMPLES = 2 * RATE
WIDTH, HEIGHT = 640, 360
EXAMPLES = (
    ("Bell on the left", "bell-left", ((-0.65, 520, 0.18),), "A golden bell rings on the left."),
    ("Bell on the right", "bell-right", ((0.65, 410, 0.26),), "A golden bell rings on the right."),
    ("Two bells", "two-bells", ((-0.53, 520, 0.12), (0.53, 410, 0.66)), "Two bells ring in turn."),
)


def _draw(path, bells):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#10283d")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((33, 30, WIDTH - 33, 280), radius=26, fill="#173852")
    draw.rectangle((0, 284, WIDTH, HEIGHT), fill="#0c1f30")
    for pan, _, _ in bells:
        x = round(WIDTH * (0.5 + pan * 0.43))
        draw.line((x, 30, x, 102), fill="#cdd9d8", width=4)
        draw.ellipse((x - 57, 246, x + 57, 267), fill="#10273a")
        draw.rounded_rectangle((x - 45, 96, x + 45, 222), radius=44, fill="#efb449")
        draw.polygon(((x - 43, 151), (x + 43, 151), (x + 60, 222), (x - 60, 222)), fill="#efb449")
        draw.ellipse((x - 60, 206, x + 60, 233), fill="#ffc971", outline="#956025", width=4)
        draw.ellipse((x - 14, 226, x + 14, 251), fill="#c48738")
        draw.arc((x - 32, 115, x + 21, 180), start=175, end=275, fill="#ffe6a8", width=4)
    image.save(path, quality=94)


def _synthesize(path, bells):
    time = np.arange(SAMPLES, dtype=np.float64) / RATE
    stereo = np.zeros((SAMPLES, 2))
    partials = ((1.0, 1.0), (2.01, 0.49), (2.76, 0.29), (4.08, 0.15), (5.43, 0.08))
    for pan, pitch, start in bells:
        level = ((1 - pan) ** 0.5, (1 + pan) ** 0.5)
        for channel, gain in enumerate(level):
            delay = 0.00055 * max(0.0, pan if channel == 0 else -pan)
            attack_time = np.maximum(time - start - delay, 0)
            voice = sum(
                amplitude * np.exp(-(2.2 + index) * attack_time)
                * np.sin(2 * np.pi * pitch * harmonic * attack_time)
                for index, (harmonic, amplitude) in enumerate(partials)
            )
            stereo[:, channel] += gain * voice * np.minimum(1.0, attack_time * 1900)
    stereo *= 0.6 / max(1.0, float(np.abs(stereo).max()))
    pcm = np.asarray(stereo * 32767, dtype="<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, RATE, SAMPLES, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())


def generate_examples(folder):
    folder = Path(folder)
    catalog = []
    for name, basename, bells, caption in EXAMPLES:
        audio, image, video = (folder / f"{basename}.{kind}" for kind in ("wav", "jpg", "mp4"))
        _draw(image, bells)
        _synthesize(audio, bells)
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-loop", "1", "-i", str(image),
            "-i", str(audio), "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(video),
        ], check=True)
        catalog.append({
            "name": name, "query": "A bell ringing", "caption": caption,
            "audio": audio.name, "image": image.name, "video": video.name,
            "source": "SceneBind · synthetic bell illustration and audio",
        })
    (folder / "examples.json").write_text(json.dumps(catalog) + "\n", encoding="utf-8")
