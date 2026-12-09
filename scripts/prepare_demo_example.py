# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare the Church Bells quickstart from authorized original media."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ID = "binaural:test:000727"
SOURCE_ID = "8VoZDct2OwI"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local/church-bells"))
    parser.add_argument("--source-video", type=Path, help="Use an already obtained full-length video.")
    parser.add_argument("--source-audio", type=Path, help="Use a separate full-length stereo track.")
    parser.add_argument("--metadata-only", action="store_true", help="Write the released label without fetching media.")
    args = parser.parse_args()
    if args.source_audio and not args.source_video:
        parser.error("--source-audio requires --source-video")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "data" / "release" / "binaural" / "test.jsonl"
    with manifest.open(encoding="utf-8") as stream:
        record = next(row for row in map(json.loads, stream) if row["sample_id"] == SAMPLE_ID)
    label = output / "annotation.json"
    label.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if args.metadata_only:
        print(label)
        return
    reproduce = [sys.executable, "-m", "data.reproduce"]
    selection = ["binaural", "test", "--sample-id", SAMPLE_ID, "--output", str(output)]
    sources = output / "binaural_test_download.json"
    if args.source_video:
        source = {
            "video": str(args.source_video.resolve(strict=True)),
            "audio": str((args.source_audio or args.source_video).resolve(strict=True)),
        }
        sources.write_text(json.dumps({SOURCE_ID: source}, indent=2) + "\n", encoding="utf-8")
    else:
        subprocess.run([*reproduce, "download", *selection], cwd=ROOT, check=True)
        source = json.loads(sources.read_text(encoding="utf-8"))[SOURCE_ID]
    subprocess.run([*reproduce, "prepare", *selection, "--sources", str(sources)], cwd=ROOT, check=True)

    prepared = json.loads((output / "binaural_test_prepare.json").read_text(encoding="utf-8"))[SAMPLE_ID]
    clip = Path(prepared["audio"]).with_name("clip.mp4")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(record["start"]),
        "-i", source["video"], "-i", prepared["audio"], "-t", str(record["end"] - record["start"]),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-movflags", "+faststart", str(clip),
    ], check=True)
    example = {
        "name": "Church Bells",
        "query": "Church bells ringing",
        "caption": record["caption"],
        "audio": Path(prepared["audio"]).relative_to(output).as_posix(),
        "image": Path(prepared["image"]).relative_to(output).as_posix(),
        "video": clip.relative_to(output).as_posix(),
    }
    (output / "examples.json").write_text(json.dumps([example], indent=2) + "\n", encoding="utf-8")
    print(f"Set SCENEBIND_EXAMPLES_DIR to {output} for the local demo.")


if __name__ == "__main__":
    main()
