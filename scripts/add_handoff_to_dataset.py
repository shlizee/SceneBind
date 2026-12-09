# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Add verified Ruoke handoff metadata to a local SceneBind dataset stage."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from scenebind._engine.datasets import av_dataset
from scenebind.checkpoints import file_sha256
from .export_hub_data import _card, _clips, _records, _rows

GPFS_TRAIN_SHA = "a1fe0be3a8875be4f7053de3068c86aaefb37698aa5d290ed6f9f813e5df6eba"


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _identity(row):
    return (
        row["clip_id"], row["video_id"], Path(row["audio_path"]).name,
        Path(row.get("video_path") or row["image_path"]).name,
    )


def _frozen_split(source, media, features, filters, split, expected_sha, expected_rows):
    if file_sha256(source) != expected_sha:
        raise ValueError(f"Binaural {split} JSON differs from the selected annotation revision")

    def read_index(_batch_files, cache_path):
        index = torch.load(cache_path, map_location="cpu", weights_only=True)
        result = {}
        for key, location in index.items():
            parts = Path(key).parts
            mapped = media / Path(*parts[parts.index("Image"):]) if "Image" in parts else Path(key)
            result[str(mapped)] = location
        return result

    with TemporaryDirectory() as directory:
        metadata = Path(directory)
        (metadata / f"{split}.json").symlink_to(source.resolve())
        with patch.object(av_dataset, "build_or_load_path_index", read_index), patch.dict(
            "os.environ", {"SCENEBIND_BINAURAL_FILTER_DIR": str(filters),
                           "BINAURAL_IGNORE_REPEAT_OVERLAP": "1", "BINAURAL_FILTER": "0"},
        ):
            frozen = av_dataset.CrossModalAVDataset(
                media, feat_dir=features, json_dir=metadata, split=split, max_slots=50,
            )
    if len(frozen.clips) != expected_rows:
        raise ValueError(f"{split} replay kept {len(frozen.clips)} rows instead of {expected_rows}")
    raw = {}
    for row in _records(source):
        identifier = _identity(row)
        if identifier in raw:
            raise ValueError("Training source identities must be unique")
        raw[identifier] = row
    selected = []
    for row in frozen.clips:
        original = raw.pop(_identity(row))
        retained = {e["event_id"] for group in ("events", "audio_only_events", "visual_only_events")
                    for e in row[group]}
        selected.append({**original, "events": [e for e in original["events"] if e["event_id"] in retained]})
    return selected


def _checked_crosswalk(path, identifiers, key):
    remaining = set(identifiers)
    for row in _read_jsonl(path):
        remaining.remove(row[key])
        yield row
    if remaining:
        raise ValueError(f"{path} is missing {len(remaining)} identifiers")


def _frame_key(row):
    return (Path(row["best_frame"]).name, row["video_id"], row["abs_timestamp"], row["best_frame_sim"])


def _train_frames(selected, samples, merged):
    index = {}
    for row in _records(merged):
        key = _frame_key(row)
        value = row["best_frame_idx"], row["n_frames_extracted"]
        if key in index and index[key] != value:
            raise ValueError("Conflicting frame selections")
        index[key] = value
    for raw, sample in zip(selected, samples, strict=True):
        start = sample["start"]
        frame_index, count = index[_frame_key(raw)]
        if not 0 <= frame_index < count <= 6:
            raise ValueError("Frame index is outside the historical extraction")
        yield {
            "sample_id": sample["sample_id"], "audio_start": start, "audio_end": sample["end"],
            "frame_index": frame_index, "frame_count": count, "frame_fps": 3,
            "frame_time_approx_seconds": round(start + frame_index / 3, 6),
        }


def add_handoff(args):
    dataset = args.dataset.resolve()
    selected = _frozen_split(args.train, args.binaural_media.resolve(), args.features, args.filters,
                             "train", GPFS_TRAIN_SHA, 38430)
    training = list(_clips(selected, "binaural", "train"))
    with TemporaryDirectory(dir=dataset.parent) as temporary:
        stage = Path(temporary) / "dataset"
        shutil.copytree(dataset, stage)
        test = list(_read_jsonl(stage / "binaural/test.jsonl"))
        sphere = list(_read_jsonl(stage / "sphere360/test.jsonl"))
        streams = {
            "binaural/train.jsonl": training,
            "reconstruction/binaural_train_frame_indices.jsonl":
                _train_frames(selected, training, args.merged),
            "reconstruction/binaural_test_frame_indices.jsonl":
                _checked_crosswalk(args.test_frames, (r["sample_id"] for r in test), "sample_id"),
            "reconstruction/sphere360_test_view_targets.jsonl":
                _checked_crosswalk(args.sphere_views,
                                   (e["view_id"] for r in sphere for e in r["events"]), "view_id"),
        }
        manifest_file = stage / "manifest.json"
        manifest = _records(manifest_file)
        for name, rows in streams.items():
            path = stage / name
            count = _rows(path, rows, manifest=name == "binaural/train.jsonl")
            manifest[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path), "rows": count}
            print(f"{name}: {count}", flush=True)
        manifest_file.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n", encoding="utf-8")
        card = _card().replace(
            "  - split: test\n    path: binaural/test.jsonl",
            "  - split: train\n    path: binaural/train.jsonl\n  - split: test\n    path: binaural/test.jsonl",
        ).replace(
            "The Sphere360 view IDs match each event's `view_id`.",
            "The Sphere360 view IDs match each event's `view_id`.\n\n"
            "The Binaural training file contains the 38,430 rows retained by the historical loader.\n"
            "The reconstruction files join Binaural frames by `sample_id` and\n"
            "Sphere360 targets by `view_id`. Binaural frame indices are zero-based in the\n"
            "historical two-second, 3 fps extraction. Approximate times are not decoded PTS.\n"
            "Sphere360 target object angles describe positions in a rendered view. The\n"
            "camera yaw/pitch and exact renderer environment require separate verification.\n\n",
        )
        (stage / "README.md").write_text(card, encoding="utf-8")
        old = Path(temporary) / "previous"
        dataset.rename(old)
        try:
            stage.rename(dataset)
        except OSError:
            old.rename(dataset)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "train", "binaural-media", "features", "filters", "merged",
                 "test-frames", "sphere-views"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    add_handoff(parser.parse_args())
