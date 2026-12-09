# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Compile the annotated release and per-view download tables from local archives."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from scenebind.checkpoints import file_sha256
from .add_handoff_to_dataset import _frozen_split, _read_jsonl, _train_frames, GPFS_TRAIN_SHA
from .export_hub_data import _clips, _records, _rows

# Pin the input revisions, including the validation mirror used for this export.
MIRROR_VAL = "b13d09d6d2542debc43a84b2bfdd020ffbb185c85c93177c926fbe2b77fa6e7e"
FROZEN_TEST = {
    "binaural": "3f9878fe752ff72fc5bbb554f05190357e51784d32ae4b3bea1ad21847787ed6",
    "sphere360": "303e9f94a14f07df8757dbe1f354755227a219b97814badd30d760a4bf7fb493",
}
SPHERE_AUX = {
    "train": "7fd66d577348a3d98de5cae3f8a3ced4fbf7b6749dccfa361ff543a0c2c0baa5",
    "val": "2a9450f5fba84659cde8c5e834aa909ebf8935e8c0b0407ed36102deb7984772",
}
UPSTREAM_TRAIN = "ed90c945a952269726fbe482ab8f747adf25783c269909e0c4d724e7fcae02d9"
CSV_FIELDS = ("sample_id", "view_id", "youtube_id", "url", "start", "end", "image_name",
              "audio_name", "frame_index", "parent_start", "parent_end")
ID = r"[A-Za-z0-9_-]{11}"
VIEW = r"(?:_[0-9]+(?:_cam_az-?[0-9]+_el-?[0-9]+)?|_obj[0-9]+_slot_az[0-9]+_el[0-9]+)"


def checked(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Unexpected input revision for {path.name}")
    return path


def source_row(clip, media, sample_id, view_id="", frame_index=""):
    image = Path(media["image_path"]).name
    audio = Path(media["audio_path"]).name
    suffix = VIEW if view_id else ""
    match = re.fullmatch(rf"({ID})_([0-9]+){suffix}\.jpg", image)
    if not match or audio != image[:-4] + ".wav":
        raise ValueError(f"{sample_id}: unrecognized or inconsistent media names {image}, {audio}")
    video, stamp = match.groups()
    start = int(stamp)
    end = start + 2
    if (video != clip["video_id"] or start != clip["abs_timestamp"]
            or (start, end) != (clip["audio_start"], clip["audio_end"])
            or start != clip["clip_start"] + clip["window_start"]
            or end != clip["clip_start"] + clip["window_end"]):
        raise ValueError(f"{sample_id}: source metadata disagrees with {image}")
    return dict(zip(CSV_FIELDS, (sample_id, view_id, video, f"https://www.youtube.com/watch?v={video}",
                                 start, end, image, audio, frame_index,
                                 clip["clip_start"], clip["clip_end"]), strict=True))


def export_split(root, dataset, split, raw, frames=None, upstream=None):
    folder = root / dataset
    folder.mkdir(exist_ok=True)
    annotations = folder / f"{split}.jsonl"
    table = root / "sources" / f"{dataset}_{split}.csv"
    auxiliary = dataset == "sphere360" and split != "test"
    if auxiliary:
        # Two clips in the pinned archive carry a malformed 12-character source ID.
        raw = [r for r in raw if re.fullmatch(ID, r["video_id"])]
    samples = _clips(raw, dataset, split, views={} if dataset == "sphere360" else None)
    count = 0
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, CSV_FIELDS, lineterminator="\n")
        writer.writeheader()

        def annotated():
            nonlocal count
            for clip, row in zip(raw, samples, strict=True):
                key = row["sample_id"]
                if dataset == "binaural":
                    fr = frames[key]
                    if (fr["audio_start"], fr["audio_end"]) != (row["start"], row["end"]):
                        raise ValueError(f"Frame window mismatch for {key}")
                    writer.writerow(source_row(clip, clip, key, frame_index=fr["frame_index"]))
                    count += 1
                else:
                    if clip["clip_id"] != f"{clip['video_id']}_{int(clip['clip_start'])}" or clip["clip_id"] not in upstream:
                        raise ValueError(f"Missing upstream parent clip for {key}")
                    for event, item in zip(clip["events"], row["events"], strict=True):
                        writer.writerow(source_row(clip, event, key, item["view_id"]))
                        if auxiliary:
                            # The archive reuses an event ID for several rendered views.
                            item["legacy_event_id"] = item["event_id"]
                            item["event_id"] = item["view_id"]
                        count += 1
                yield row

        n = _rows(annotations, annotated(), manifest=True)
    print(f"{dataset}/{split}: {n} annotated windows, {count} source records", flush=True)
    return {annotations: n, table: count}


def build(args, root):
    (root / "sources").mkdir()
    reconstruction = root / "reconstruction"
    reconstruction.mkdir()
    files = {}
    upstream = set(checked(args.upstream_train, UPSTREAM_TRAIN).read_text().splitlines())
    for dataset in ("binaural", "sphere360"):
        for split in ("train", "val", "test"):
            frames = None
            if split == "test":
                path = getattr(args, f"{dataset}_test")
                raw = _records(checked(path, FROZEN_TEST[dataset]))
            elif dataset == "binaural":
                sha, n = (GPFS_TRAIN_SHA, 38430) if split == "train" else (MIRROR_VAL, 1048)
                raw = _frozen_split(getattr(args, f"binaural_{split}"), args.binaural_media.resolve(),
                                    args.features, args.filters, split, sha, n)
                if split == "val":
                    digest = hashlib.sha256("".join(x + "\n" for x in sorted(r["clip_id"] for r in raw)).encode())
                    if digest.hexdigest() != "8327ac337fbbda6a7f9f24bfbd9a5e458e2a9ce9aa290971c1ab28a0da482e9f":
                        raise ValueError("Validation cohort differs from the paper cohort")
            else:
                raw = _records(checked(args.sphere360_aux / f"{split}.json", SPHERE_AUX[split]))
            if dataset == "binaural":
                frame_path = reconstruction / f"binaural_{split}_frame_indices.jsonl"
                files[frame_path] = _rows(frame_path, _train_frames(raw, _clips(raw, dataset, split), args.merged))
                frames = {r["sample_id"]: r for r in _read_jsonl(frame_path)}
            files.update(export_split(root, dataset, split, raw, frames, upstream))
    for name, sha in {
        "reconstruction/sphere360_test_view_targets.jsonl": "b4758d21a9b23dd5aeefc918da366f9de9a315997083e78531e6bf2e8c0fe5a8",
        "evaluation/sphere360_hard_pools.jsonl": "1f14c51516ebf0dbfef2d8d970c624e29a06f76dd23e2602d736a4fd86b4df88",
    }.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(checked(args.hub_stage / name, sha), path)
        files[path] = sum(1 for _ in _read_jsonl(path))
    manifest = {str(p.relative_to(root)): {"rows": n, "bytes": p.stat().st_size, "sha256": file_sha256(p)}
                for p, n in sorted(files.items())}
    # Preserve previously issued sample/view IDs and frame crosswalks byte for byte.
    for name in (
        "binaural/train.jsonl", "binaural/test.jsonl", "sphere360/test.jsonl",
        "reconstruction/binaural_train_frame_indices.jsonl", "reconstruction/binaural_test_frame_indices.jsonl",
    ):
        checked(args.hub_stage / name, manifest[name]["sha256"])
    (root / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binaural-train", "binaural-val", "binaural-test", "sphere360-aux", "sphere360-test",
                "binaural-media", "features", "filters", "merged", "upstream-train", "hub-stage", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp) / "release"
        root.mkdir()
        build(args, root)
        root.rename(args.output)
