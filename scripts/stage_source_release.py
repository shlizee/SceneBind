# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Overlay the verified source release onto the existing SceneBind Hub dataset stage."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from scenebind.checkpoints import file_sha256
from .export_hub_data import _card, _records


def stage_release(data, hub):
    release = data / "release"
    files = _records(release / "source_manifest.json")
    manifest = _records(hub / "manifest.json")
    card = _card().replace(
        "  - split: test\n    path: binaural/test.jsonl",
        "  - split: train\n    path: binaural/train.jsonl\n"
        "  - split: validation\n    path: binaural/val.jsonl\n"
        "  - split: test\n    path: binaural/test.jsonl",
    ).replace(
        "- config_name: audiocaps",
        "- config_name: sphere360_auxiliary\n  data_files:\n"
        "  - split: train\n    path: sphere360/train.jsonl\n"
        "  - split: validation\n    path: sphere360/val.jsonl\n- config_name: audiocaps",
    ).replace("## Source access", """## Download and reconstruct a split

Use the annotated JSONL files in `binaural/` and `sphere360/`. The six CSVs in
`sources/` list YouTube URLs, absolute window bounds and paired media names.
Run `bash reproduce_splits.sh smoke local` after setup to download and process
one example from each split. Use `full` for the complete source tables.
`reproduce.py` also indexes locally available historical media pairs. See [commands, split provenance and coverage](SOURCES.md).

Binaural validation uses the local annotation mirror and the verified 1,048-row
cohort. Sphere360 train and validation are auxiliary curation splits. The paper
uses Sphere360 test for zero-shot evaluation.

## Source access""")
    with TemporaryDirectory(dir=hub.parent) as tmp:
        root = Path(tmp) / "dataset"
        shutil.copytree(hub, root)
        for name, spec in files.items():
            src = release / name
            if file_sha256(src) != spec["sha256"]:
                raise ValueError(f"Source release checksum failed for {name}")
            dest = root / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
        manifest.update(files)
        for src in (data / "reproduce.py", data / "reproduce_splits.sh", data / "SOURCES.md",
                    release / "source_manifest.json"):
            shutil.copyfile(src, root / src.name)
            manifest[src.name] = {"bytes": src.stat().st_size, "sha256": file_sha256(src)}
        (root / "manifest.json").write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")
        (root / "README.md").write_text(card)
        backup = Path(tmp) / "previous"
        hub.rename(backup)
        try:
            root.rename(hub)
        except OSError:
            backup.rename(hub)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--hub-stage", type=Path, required=True)
    args = parser.parse_args()
    stage_release(args.data, args.hub_stage.resolve())
