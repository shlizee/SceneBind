# Data preparation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Fetch authorized source videos, extract release windows, or index historical media pairs."""

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory


def unique(rows, field):
    seen = set()
    for row in rows:
        if row[field] not in seen:
            seen.add(row[field])
            yield row


def fetch(row, dataset, root):
    video = row["youtube_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video):
        raise ValueError(f"Invalid YouTube ID {video!r}")
    root.mkdir(parents=True, exist_ok=True)
    # Separate streams retain the original timestamp origins and codec priming.
    channels = 2 if dataset == "binaural" else 4
    downloader = os.environ.get("SPHERE360_YT_DLP", "yt-dlp") if dataset == "sphere360" else "yt-dlp"
    files = {}
    for modality, fmt in (("video", "bv"), ("audio", f"ba[audio_channels={channels}]")):
        name = subprocess.check_output([
            downloader, "--ignore-config", "--no-playlist", "--no-simulate", "--no-progress",
            "--format", fmt, "--output", str(root / video / f"{modality}.%(ext)s"),
            "--print", "after_move:filepath", "--", f"https://www.youtube.com/watch?v={video}",
        ], text=True).strip()
        path = Path(name).resolve(strict=True)
        streams = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,channels", "-of", "json", str(path),
        ]))["streams"]
        if not any(s["codec_type"] == modality and (modality == "video" or s.get("channels") == channels)
                   for s in streams):
            raise ValueError(f"{path} has an unexpected {modality} stream")
        files[modality] = str(path)
    return files


def historical_pair(row, roots):
    image, audio = row["image_name"], row["audio_name"]
    if Path(image).name != image or Path(audio).name != audio:
        raise ValueError("Expected media basenames in the source table")
    for root in roots:
        files = {"audio": root / "Audio" / audio, "image": root / "Image" / image}
        if all(path.is_file() for path in files.values()):
            return {k: str(path.resolve()) for k, path in files.items()}
    raise FileNotFoundError(f"Missing pair {image}, {audio}")


def sphere_window(video, audio, start, duration, output):
    import soundfile as sf

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        wav = Path(tmp) / "foa.wav"
        clip = Path(tmp) / "panorama.mkv"
        ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i"]
        subprocess.run([*ffmpeg, str(audio), "-t", str(duration), "-map", "0:a:0",
                        "-c:a", "pcm_f32le", str(wav)], check=True)
        info = sf.info(wav)
        if info.channels != 4 or abs(info.duration - duration) > 0.002:
            raise ValueError("Expected a complete four-channel Sphere360 audio window")
        subprocess.run([*ffmpeg, str(video), "-t", str(duration), "-map", "0:v:0",
                        "-c:v", "ffv1", "-threads", "4", str(clip)], check=True)
        vduration = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
            "format=duration", "-of", "default=nw=1:nk=1", str(clip)], text=True)
        if abs(float(vduration) - duration) > 0.1:
            raise ValueError("Incomplete panoramic video window")
        wav.replace(output / wav.name)
        clip.replace(output / clip.name)
    return {"foa": str((output / wav.name).resolve()), "panorama": str((output / clip.name).resolve())}


def prepare(row, args, sources):
    video = row["youtube_id"]
    start, end = float(row["start"]), float(row["end"])
    output = args.output / args.dataset / args.split / row["sample_id"].replace(":", "_")
    if args.parent_media:
        parent = f"{video}_{int(float(row['parent_start']))}"
        return sphere_window(args.parent_media / "video" / f"{parent}.mp4",
                             args.parent_media / "audio" / f"{parent}.wav",
                             start - float(row["parent_start"]), end - start, output)
    source = sources[video]
    video_file = source["video"] if isinstance(source, dict) else source
    audio_file = source["audio"] if isinstance(source, dict) else source
    if args.dataset == "sphere360":
        return sphere_window(video_file, audio_file, start, end - start, output)
    from scenebind.datasets import Sample
    from scenebind.prepare import prepare_sample

    sample = Sample(row["sample_id"], args.dataset, args.split, video, "", start=start, end=end)
    files = prepare_sample(sample, video_file, output, audio_source=audio_file,
                           frame_index=int(row["frame_index"]), historical_binaural=True)
    return {k: str(path.resolve()) for k, path in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "prepare", "index"))
    parser.add_argument("dataset", choices=("binaural", "sphere360"))
    parser.add_argument("split", choices=("train", "val", "test"))
    here = Path(__file__).resolve().parent
    parser.add_argument("--data-root", type=Path, default=here / "release" if (here / "release").is_dir() else here)
    parser.add_argument("--output", required=True, type=Path, help="Local working directory")
    parser.add_argument("--sources", type=Path, help="JSON mapping YouTube IDs to full-length local files")
    parser.add_argument("--parent-media", type=Path, help="Sphere360 ten-second video/ and audio/ archive")
    parser.add_argument("--media-root", dest="roots", type=Path, action="append",
                        help="Root containing historical Image/ and Audio/ pairs. Repeat as needed.")
    parser.add_argument("--sample-id", help="Select one annotated window by its release sample ID")
    parser.add_argument("--limit", type=int, help="Maximum sources (download), windows (prepare) or pairs (index)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.action == "prepare" and bool(args.sources) == bool(args.parent_media):
        parser.error("prepare requires one of --sources or --parent-media")
    if args.parent_media and args.dataset != "sphere360":
        parser.error("--parent-media requires Sphere360")
    if args.action == "index" and not args.roots:
        parser.error("index requires at least one --media-root")
    sources = json.loads(args.sources.read_text()) if args.sources else {}
    args.output.mkdir(parents=True, exist_ok=True)
    result = {}
    failed = 0
    with (args.data_root / "sources" / f"{args.dataset}_{args.split}.csv").open(newline="") as f:
        rows = csv.DictReader(f)
        if args.sample_id:
            rows = (row for row in rows if row["sample_id"] == args.sample_id)
        if args.action != "index":
            rows = unique(rows, "youtube_id" if args.action == "download" else "sample_id")
        for row in itertools.islice(rows, args.limit):
            key = row["sample_id"]
            try:
                if args.action == "download":
                    key = row["youtube_id"]
                    result[key] = fetch(row, args.dataset, args.output / args.dataset / "originals")
                elif args.action == "prepare":
                    result[key] = prepare(row, args, sources)
                else:
                    key = row["view_id"] or key
                    result[key] = historical_pair(row, args.roots)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
                failed += 1
                print(f"{key}: {exc}", file=sys.stderr)
    if args.sample_id and not (result or failed):
        parser.error(f"No window {args.sample_id!r} in the selected split")
    dest = args.output / f"{args.dataset}_{args.split}_{args.action}.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, delete=False) as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    Path(out.name).replace(dest)
    print(f"{len(result)} ready, {failed} failed. Map: {dest}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
