# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage the SceneBind dataset card, manifests and frozen benchmark pools."""

import argparse
import json
import math
from pathlib import Path
import re
from shutil import copytree
from tempfile import TemporaryDirectory

from scenebind._engine.datasets.spatial_bins import (
    azimuth_to_class, distance_to_class, elevation_to_class,
)
from scenebind.checkpoints import file_sha256
from scenebind.datasets import load_manifest
from scenebind.export import audiocaps_rows, coco_rows

INTERNAL_PATH = re.compile(r"/(?:gpfs|mnt|home|scratch|tmp)/", re.IGNORECASE)


def _records(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _text_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\n")
            if line.strip() and not line.startswith("#"):
                yield line


def _rows(path, rows, *, manifest=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            text = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            if INTERNAL_PATH.search(text):
                raise ValueError(f"An internal path was detected in {path.name}, row {count + 1}")
            out.write(text + "\n")
            count += 1
    if manifest and sum(1 for _ in load_manifest(path)) != count:
        raise ValueError(f"Manifest row count failed: {path.name}")
    return count


def _number(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    return None


def _event(row, view_id=None):
    event = {
        "event_id": str(row["event_id"]),
        "text": str(row.get("semantic_anno") or row.get("object") or row.get("semantic_tag") or "event"),
        "modality": row["modality"],
        "cluster_id": str(row["cluster_id"]) if row.get("cluster_id") is not None else None,
    }
    event["coordinates"] = {
        "azimuth_deg": _number(row.get("azimuth")),
        "elevation_deg": _number(row.get("elevation")),
        "distance_m": _number(row.get("distance_meters")),
    }
    event["spatial"] = {
        field: quantize(event["coordinates"][coordinate]) if event["coordinates"][coordinate] is not None else None
        for field, coordinate, quantize in (
            ("azimuth", "azimuth_deg", azimuth_to_class),
            ("elevation", "elevation_deg", elevation_to_class),
            ("distance", "distance_m", distance_to_class),
        )
    }
    if view_id is not None:
        event["view_id"] = view_id
        event["object_id"] = str(row["object_id"]) if row.get("object_id") is not None else None
    return event


def _clips(clips, dataset, split, *, views=None):
    for index, clip in enumerate(clips):
        key = f"{dataset}:{split}:{index:06d}"
        events = []
        for offset, item in enumerate(clip["events"]):
            view = None
            if views is not None:
                view = f"{key}:view:{offset:03d}"
                alias = _path_key(item["audio_path"] + "::" + item["image_path"])
                if alias in views:
                    raise ValueError("A Sphere360 view alias is ambiguous")
                views[alias] = view
            events.append(_event(item, view))
        yield {
            "sample_id": key, "legacy_clip_id": str(clip["clip_id"]),
            "dataset": dataset, "split": split, "source_id": str(clip["video_id"]),
            "caption": str(clip.get("scene_description") or ""),
            "start": clip["audio_start"], "end": clip["audio_end"],
            "frame_time": clip.get("frame_time"), "events": events,
        }


def _path_key(value):
    audio, image = value.split("::")
    return Path(audio).name, Path(image).name


def _pool_file(folder, pattern):
    names = sorted(folder.glob(pattern))
    if len(names) != 1:
        raise ValueError(f"Expected one frozen pool matching {pattern}")
    return names[0]


def _sphere_pools(folder, views):
    source = _pool_file(folder, "sphere360*hard_scene_active_pool.txt")
    queries = _pool_file(folder, "sphere360*hard_query_keys.txt")
    query_set = {views[_path_key(row)] for row in _text_rows(queries)}
    for row in _text_rows(source):
        query, clip_id, pool = row.split("\t")
        query_id = views[_path_key(query)]
        candidates = [views[_path_key(key)] for key in pool.split(",") if key]
        if query_id not in query_set or query_id not in candidates:
            raise ValueError("Sphere360 query is missing from its frozen cohort or pool")
        query_set.remove(query_id)
        yield {
            "query_view_id": query_id, "legacy_clip_id": clip_id,
            "candidate_view_ids": candidates,
        }
    if query_set:
        raise ValueError("Frozen Sphere360 queries were not fully exported")


def _legacy_pool_tables(source, output):
    for path in sorted(source.glob("*binaural*")):
        lines = list(_text_rows(path))
        if not lines or any(INTERNAL_PATH.search(line) for line in lines):
            raise ValueError(f"Unexpected content in {path.name}")
        schema = next((line for line in path.read_text(encoding="utf-8").splitlines()
                       if line.startswith("# columns:") and not INTERNAL_PATH.search(line)), None)
        prefix = [schema] if schema else []
        target = output / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(prefix + lines) + "\n", encoding="utf-8")


def _card():
    return """---
license: other
pretty_name: SceneBind Bench
arxiv: 2607.15265
task_categories:
- feature-extraction
tags:
- audio-visual
- binaural
- spatial-grounding
configs:
- config_name: binaural
  data_files:
  - split: test
    path: binaural/test.jsonl
- config_name: sphere360
  data_files:
  - split: test
    path: sphere360/test.jsonl
- config_name: audiocaps
  data_files:
  - split: train
    path: audiocaps/train.jsonl
  - split: validation
    path: audiocaps/val.jsonl
- config_name: coco
  data_files:
  - split: train
    path: coco/train.jsonl
  - split: validation
    path: coco/val.jsonl
---

# SceneBind Bench

Metadata for Binaural and Sphere360 evaluation and the AudioCaps and COCO
training inputs used by SceneBind. The package is organized for browsing
annotations and resolving original source IDs, following the metadata-first
layout of the [SAVVY-Bench dataset](https://huggingface.co/datasets/uwneuroai/SAVVY-Bench).

[Project](https://scenebind.github.io/) ·
[Code](https://github.com/shlizee/SceneBind) ·
[Model](https://huggingface.co/uwneuroai/SceneBind) ·
[Hugging Face Demo](https://huggingface.co/spaces/lasiafei/SceneBind-Demo)

## Load the annotations

Once the dataset is available on the Hub, set `SCENEBIND_DATASET_REPO`
to its dataset repo ID (for example `OWNER/SceneBind-Bench`) and
`SCENEBIND_DATASET_REVISION` to a full commit SHA from Files and versions.
Install Hugging Face Datasets with `python -m pip install datasets`.

```python
import os

from datasets import load_dataset

rows = load_dataset(
    os.environ["SCENEBIND_DATASET_REPO"],
    "binaural",
    split="test",
    revision=os.environ["SCENEBIND_DATASET_REVISION"],
    streaming=True,
)
example = next(iter(rows))
print(example["sample_id"], example["caption"])
```

From a downloaded or staged dataset directory, read the same annotations
directly with Python's standard library.

```python
import json
from pathlib import Path

with Path("binaural/test.jsonl").open(encoding="utf-8") as annotations:
    example = json.loads(next(annotations))
print(example["sample_id"], example["caption"])
```

Use the split files to build benchmark query sets or join annotations to
your prepared media by `sample_id`. Obtain original media separately.

## Source access

| Configuration | Source IDs and annotations |
| --- | --- |
| Binaural | YouTube source IDs, absolute audio windows, scene captions and object annotations. Recover exact representative frames from the original reconstruction records. |
| Sphere360 | YouTube IDs, audio windows, and spatial events. The frozen hard-pool file under `evaluation/` links generated views by stable view IDs. Exact historical rendering requires the corresponding projection, pose and FOA/HRTF settings. |
| AudioCaps | Original YouTube IDs, ten-second timestamps, captions and event annotations. Follow the [AudioCaps procedures](https://github.com/cdjkim/audiocaps). |
| COCO | COCO 2017 image IDs, scene/object text and spatial bins. Obtain the images from [COCO](https://cocodataset.org/#download). |

Obtain and process source media locally under the relevant provider terms.
The [SceneBind paper](https://arxiv.org/abs/2607.15265) describes the training and
evaluation cohorts. The [project page](https://scenebind.github.io/) links the
paper and release information.

## Schema and evaluation

Manifests are JSONL. Each row identifies the dataset, split, stable sample
ID, source ID and caption. Audio/video datasets carry absolute source start
and end seconds. Object annotations include semantic text, modality and
available spatial values. Missing coordinates and frame timestamps are null.
The Binaural benchmark's legacy query and pool IDs are in
`evaluation/binaural_legacy/` and join through `legacy_clip_id`.
The Sphere360 view IDs match each event's `view_id`. See `manifest.json`
for file sizes, row counts and SHA-256 checksums.

## Acknowledgments

- **COCO 2017.** Tsung-Yi Lin and colleagues and the COCO Consortium provided image annotations used in Stage 1. The SceneBind export reformats the annotations and adds spatial bins. [Paper](https://doi.org/10.1007/978-3-319-10602-1_48) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **AudioCaps.** Chris Dongjoo Kim, Byeongchang Kim, Hyunmin Lee, and Gunhee Kim provided audio captions used in Stage 1. [Paper](https://aclanthology.org/N19-1011/) · [Dataset terms](https://github.com/cdjkim/audiocaps#citation) · [MIT software license](https://github.com/cdjkim/audiocaps/blob/9da84a14b7bc55cd2acc882286fae3812bc17ab6/LICENSE)

## License

[ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) applies to
SceneBind's database rights in the collection. Individual contents carry
their applicable upstream terms.

- AudioCaps describes its dataset as available for academic use only. The
  [AudioCaps dataset terms](https://github.com/cdjkim/audiocaps#citation) apply to its captions.
  The [MIT license](licenses/AudioCaps-MIT.txt) covers upstream software.
- The COCO Consortium licenses its annotations under
  [CC BY 4.0](licenses/COCO-CC-BY-4.0.txt). The SceneBind export reformats
  annotations and adds spatial bins. See the [COCO terms](https://cocodataset.org/dataset/termsofuse.htm)
  for the separate terms applicable to source images.

Follow the respective provider terms when obtaining and processing source media.

## Citation

```bibtex
@inproceedings{chen2026scenebind,
  title = {SceneBind: Binding What and Where Across Vision, Audio and Language},
  author = {Chen, Mingfei and Cui, Zijun and Zhang, Ruoke and Ryu, Hyeonggon and Shlizerman, Eli},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=LfcBS0p58e}
}
```
"""


def export_data(benchmark, audiocaps, coco, output):
    benchmark = Path(benchmark)
    audiocaps = Path(audiocaps)
    coco = Path(coco)
    root = Path(output)
    if root.exists():
        raise FileExistsError(root)
    with TemporaryDirectory(dir=root.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        views = {}
        source = benchmark / "source_jsons"
        pools = benchmark / "query_pools"
        streams = [
            ("binaural/test.jsonl", _clips(_records(_pool_file(source, "binaural__*.json")), "binaural", "test")),
            ("sphere360/test.jsonl", _clips(_records(_pool_file(source, "sphere360__*.json")), "sphere360", "test", views=views)),
        ]
        for split in ("train", "val"):
            streams.extend((
                (f"audiocaps/{split}.jsonl", audiocaps_rows(audiocaps / f"{split}_text_embs.pt", split=split)),
                (f"coco/{split}.jsonl", coco_rows(coco / f"{split}.json", split=split)),
            ))
        counts = {name: _rows(stage / name, rows, manifest=True) for name, rows in streams}
        name = "evaluation/sphere360_hard_pools.jsonl"
        counts[name] = _rows(stage / name, _sphere_pools(pools, views))
        _legacy_pool_tables(pools, stage / "evaluation" / "binaural_legacy")
        license_dir = Path(__file__).resolve().parents[1] / "data" / "licenses"
        copytree(license_dir, stage / "licenses")
        files = {
            path.relative_to(stage).as_posix(): {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
            for path in sorted(stage.rglob("*")) if path.is_file()
        }
        for name, count in counts.items():
            files[name]["rows"] = count
        (stage / "manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
        (stage / "README.md").write_text(_card(), encoding="utf-8")
        stage.rename(root)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--audiocaps", required=True, help="Directory containing the text embedding caches")
    parser.add_argument("--coco", required=True, help="Directory containing the SceneBind annotation JSONs")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(export_data(args.benchmark, args.audiocaps, args.coco, args.output), indent=2))
