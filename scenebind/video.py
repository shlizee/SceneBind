# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Decode video windows and find the best scoring visual frame."""

from itertools import zip_longest
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .matching import score_pair
from .types import VideoPairScore

VIDEO_FORMATS = (".mp4", ".webm", ".mov", ".mkv")
VIDEO_FPS = 4
WINDOW_SECONDS = 2
_PROTOCOLS = ("-protocol_whitelist", "file,pipe")


class VideoInputError(ValueError):
    """A video or window that could not be decoded."""


def _run(executable, *args):
    return subprocess.run(
        [executable, "-v", "error", *_PROTOCOLS, *args],
        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=25,
    )


def video_window(path, start_sec, folder, *, preview=False):
    path = Path(path).resolve()
    if path.suffix.lower() not in VIDEO_FORMATS:
        raise VideoInputError("Use MP4, WebM, MOV, or MKV video.")
    try:
        probe = _run(
            "ffprobe", "-show_entries", "stream=codec_type,channels", "-of", "json", str(path),
        )
        streams = json.loads(probe.stdout)["streams"]
        first_audio = next((s for s in streams if s["codec_type"] == "audio"), {})
        inputs = ("-nostdin", "-threads", "2", "-ss", str(start_sec), "-i", str(path))
        scale = "scale=1280:1280:force_original_aspect_ratio=decrease"
        fps = f"fps={VIDEO_FPS}:start_time=0,"
        _run(
            "ffmpeg", *inputs, "-map", "0:v:0",
            "-vf", (scale if preview else fps + scale),
            "-t", str(WINDOW_SECONDS), "-frames:v", str(1 if preview else WINDOW_SECONDS * VIDEO_FPS),
            "-threads", "1", str(folder / "frame-%02d.png"),
        )
        frames = sorted(folder.glob("frame-*.png"))
        if not frames:
            raise VideoInputError("Choose a start time inside the video.")
        audio = None
        if first_audio.get("channels") == 2:
            audio = folder / "audio.wav"
            _run(
                "ffmpeg", *inputs, "-map", "0:a:0", "-t", str(WINDOW_SECONDS),
                "-vn", "-c:a", "pcm_f32le", str(audio),
            )
            if audio.stat().st_size <= 128:
                audio = None
        return frames, audio
    except (subprocess.SubprocessError, OSError, KeyError, json.JSONDecodeError) as exc:
        raise VideoInputError("The video could not be decoded. Check FFmpeg and the input file.") from exc


def score_video(model, generated, *, reference, caption, start_sec, slot_weight):
    if not math.isfinite(start_sec) or start_sec < 0:
        raise VideoInputError("Start time must be finite and nonnegative.")

    with TemporaryDirectory(prefix="scenebind-video-") as temp:
        folder = Path(temp)
        reference_folder = folder / "reference"
        reference_folder.mkdir()
        frames, audio_path = video_window(generated, start_sec, folder)
        ref_frames, ref_audio_path = (
            video_window(reference, start_sec, reference_folder) if reference is not None else ([], None)
        )
        audio = model.encode_audio(audio_path) if audio_path is not None else None
        ref_audio = model.encode_audio(ref_audio_path) if ref_audio_path is not None else None
        text = model.encode_text(caption, clauses=(caption,)) if caption else None
        scores = {}

        def keep_best(key, left, right, time=None):
            if left is None or right is None:
                return
            score = score_pair(left, right, slot_weight=slot_weight)
            if key not in scores or score.combined_score > scores[key].score.combined_score:
                scores[key] = VideoPairScore(score, time)

        keep_best("a_t", audio, text)
        keep_best("ref_a_t", ref_audio, text)
        keep_best("a_a", audio, ref_audio)
        for index, (frame, ref_frame) in enumerate(zip_longest(frames, ref_frames)):
            time = start_sec + index / VIDEO_FPS
            image = model.encode_image(frame) if frame is not None else None
            ref_image = model.encode_image(ref_frame) if ref_frame is not None else None
            keep_best("a_v", audio, image, time)
            keep_best("v_t", image, text, time)
            keep_best("ref_a_v", ref_audio, ref_image, time)
            keep_best("ref_v_t", ref_image, text, time)
            keep_best("v_v", image, ref_image, time)
        pairs = ("a_v", "a_t", "v_t", "ref_a_v", "ref_a_t", "ref_v_t", "a_a", "v_v")
        return {key: scores[key] for key in pairs if key in scores}
