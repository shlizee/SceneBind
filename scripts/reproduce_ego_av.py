# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare EPIC inputs and evaluate SceneBind sounding-region masks."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from tqdm import tqdm

from scripts.reproduce_paper import model_from_args


EGO_REVISION = "9a97e6587b52f22f6e4ec834072cf0b3b2a4f162"
EPIC_REVISION = "ea8b40457a400c3fffa1c7f406ef3dc169cc2522"
EGO_ANNOTATIONS = f"https://raw.githubusercontent.com/WikiChao/Ego-AV-Loc/{EGO_REVISION}/data/soundingobject.json"
EPIC_TEST = f"https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/{EPIC_REVISION}/EPIC_100_test_timestamps.csv"
THRESHOLDS = np.linspace(0, 1, 21)


def obtain(url, path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=30) as reply:
            data = reply.read()
        path.write_bytes(data)
    return path


def official_rows(args):
    metadata = args.output / "metadata"
    annotations = args.annotations or obtain(EGO_ANNOTATIONS, metadata / "soundingobject.json")
    timestamps = args.timestamps or obtain(EPIC_TEST, metadata / "EPIC_100_test_timestamps.csv")
    with timestamps.open(encoding="utf-8-sig", newline="") as stream:
        allowed = {
            (row["video_id"], int(row["start_frame"]), int(row["stop_frame"]))
            for row in csv.DictReader(stream)
        }
    for item in json.loads(annotations.read_text(encoding="utf-8")):
        name = item["video"]
        video, start, end, first, last = name.split("-")
        first, last = int(first), int(last)
        if (video, first, last) not in allowed:
            continue
        frame = int(item["frame"])
        if not first <= frame <= last:
            raise ValueError(f"Annotation {name} frame {frame} is outside the segment")
        yield dict(item, video_id=video, clip_key=name, start=start, end=end, frame_offset=frame - first)


def seconds(value):
    hours, minutes, remaining = value.split(":")
    return 3600 * int(hours) + 60 * int(minutes) + float(remaining)


def ffmpeg(output, *options):
    if output.is_file() and output.stat().st_size:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *options, str(staged)], check=True)
        if not staged.is_file() or staged.stat().st_size == 0:
            raise ValueError(f"FFmpeg produced no output for {output.name}")
        staged.replace(output)


def prepare(args, row, videos):
    source = videos[row["video_id"].casefold()]
    folder = args.output / "media" / row["clip_key"]
    audio = folder / "stereo.wav"
    image = folder / f"frame-{row['frame']}.jpg"
    ffmpeg(audio, "-ss", row["start"], "-i", str(source), "-t",
           str(seconds(row["end"]) - seconds(row["start"])), "-map", "0:a:0",
           "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le")
    select = f"select=eq(n\\,{row['frame_offset']})"
    ffmpeg(image, "-ss", row["start"], "-i", str(source), "-map", "0:v:0",
           "-vf", select, "-frames:v", "1", "-q:v", "2")
    return audio, image


def iou(mask, boxes):
    height, width = mask.shape
    target = np.zeros_like(mask, dtype=bool)
    for x0, y0, x1, y1 in np.clip(boxes, 0, 1):
        left, right = round(x0 * width), round(x1 * width)
        top, bottom = round(y0 * height), round(y1 * height)
        target[top:bottom, left:right] = True
    union = np.count_nonzero(mask | target)
    return float(np.count_nonzero(mask & target) / union) if union else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--epic-root", type=Path, help="Authorized original EPIC-KITCHENS-100 videos.")
    source.add_argument("--prepared-manifest", type=Path, help="Prepared Ego JSONL with bbox and relative audio/frame paths.")
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--annotations", type=Path, help="Optional local official soundingobject.json.")
    parser.add_argument("--timestamps", type=Path, help="Optional local EPIC test timestamp CSV.")
    parser.add_argument("--checkpoints", type=Path, default=Path("local/checkpoints"))
    parser.add_argument("--dependencies", type=Path, default=Path("local"))
    parser.add_argument("--checkpoint", choices=("ground_50slot", "ground", "retrieval_ft_50slot", "retrieval_ft"),
                        default="ground_50slot")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("local/ego-results"))
    args = parser.parse_args()
    if (args.prepared_manifest is None) != (args.prepared_root is None):
        parser.error("--prepared-manifest and --prepared-root are used together")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if args.epic_root:
        videos = {p.stem.casefold(): p for p in args.epic_root.rglob("*") if p.suffix.lower() == ".mp4"}
        by_clip = sorted(official_rows(args), key=lambda row: (row["clip_key"], row["frame"]))
        selected = by_clip[:args.limit]
        missing = sorted({row["video_id"] for row in selected if row["video_id"].casefold() not in videos})
        if missing:
            parser.error("Missing original EPIC videos: " + ", ".join(missing))
        inputs = ((row, prepare(args, row, videos)) for row in selected)
    else:
        with args.prepared_manifest.open(encoding="utf-8") as stream:
            selected = [json.loads(line) for line in stream if line.strip()][:args.limit]
        inputs = (
            (row, (args.prepared_root / row["relative_audio32_path"], args.prepared_root / row["relative_frame_path"]))
            for row in selected
        )
    if not selected:
        parser.error("The selected Ego-AV-Loc test split is empty.")

    model = model_from_args(args, args.checkpoint)
    encode_audio = lru_cache(maxsize=1)(model.backend.encode_ego_av_audio)
    per_frame = []
    for row, (audio, image) in tqdm(inputs, total=len(selected), desc="Ego-AV-Loc"):
        result = model.backend.localize_encoded_audio(encode_audio(audio), image, output_size=(456, 256))
        overlap = iou(result.mask.numpy(), row["bbox"])
        per_frame.append({"frame": row.get("sample_id", str(image)), "iou": overlap})
    overlap = np.array([entry["iou"] for entry in per_frame])
    curve = (overlap[:, None] >= THRESHOLDS).mean(axis=0)
    auc = float(((curve[1:] + curve[:-1]) * np.diff(THRESHOLDS) / 2).sum())
    report = {
        "frames": len(per_frame),
        "checkpoint": args.checkpoint,
        **{f"ciou@{t:.1f}": float((overlap >= t).mean()) for t in (0.2, 0.3, 0.4)},
        "auc": auc,
        "mean_iou": float(overlap.mean()),
        "iou_thresholds": THRESHOLDS.tolist(),
        "success_curve": curve.tolist(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output / "frames.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in per_frame), encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
