# Demo code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Read the demo's media catalog from a configured directory."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path


TASKS = ("ground", "retrieve", "gen_score", "localize_av")
BUNDLED_CATALOGS = ("ego-av-loc",)


@dataclass(frozen=True)
class Example:
    name: str
    query: str
    caption: str
    audio: str
    image: str
    video: str | None
    tasks: tuple[str, ...] = TASKS
    start: float = 0
    preview_audio: str | None = None
    candidates: tuple[str, ...] = ()
    retrieval_query: str = ""
    reference: str | None = None
    reference_audio: str | None = None
    source: str = ""
    source_url: str = ""
    reference_source: str = ""
    reference_url: str = ""
    license: str = ""
    license_url: str = ""
    changes: str = ""

    def media_paths(self):
        return filter(None, (
            self.audio, self.image, self.video, self.preview_audio, self.reference, self.reference_audio,
        ))


def load_examples(directory=None):
    directory = directory or os.environ.get("SCENEBIND_EXAMPLES_DIR")
    if not directory:
        return []
    folder = Path(directory).expanduser().resolve()
    manifest = folder / "examples.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{manifest} must contain a list of example scenes.")

    examples = []
    names = set()
    for row in rows:
        name = row["name"]
        tasks = row.get("tasks", list(TASKS))
        if not isinstance(tasks, list) or any(task not in TASKS for task in tasks):
            raise ValueError(f"{name} requires a list of tasks from {TASKS}.")
        query, caption = row.get("query", ""), row.get("caption", "")
        required = [name]
        if "ground" in tasks:
            required.append(query)
        if not tasks or "gen_score" in tasks or "retrieve" in tasks:
            required.append(caption)
        if any(not isinstance(value, str) or not value.strip() for value in required):
            raise ValueError(f"{manifest} requires a name and the selected tasks' query or caption.")
        if name in names:
            raise ValueError(f"Duplicate example name in {manifest}: {name}")
        names.add(name)
        start = row.get("start", 0)
        if type(start) not in (int, float) or not math.isfinite(start) or not 0 <= start <= 300:
            raise ValueError(f"{name} requires a start time between 0 and 300 seconds.")

        def media(key, suffix, required=True):
            value = row.get(key)
            if value is None and not required:
                return None
            if not isinstance(value, str):
                raise ValueError(f"{name} requires a {key} path.")
            path = (folder / value).resolve()
            if not path.is_relative_to(folder) or path.suffix.lower() != suffix or not path.is_file():
                raise ValueError(f"{name} requires an existing {suffix} file inside {folder}.")
            return str(path)

        candidates = row.get("candidates", [])
        if not isinstance(candidates, list) or any(not isinstance(value, str) for value in candidates):
            raise ValueError(f"{name} requires a list of candidate names.")
        examples.append(Example(
            name, query, caption, media("audio", ".wav"), media("image", ".jpg"),
            media("video", ".mp4", required="gen_score" in tasks), tuple(tasks), start,
            preview_audio=media("preview_audio", ".wav", required=False),
            candidates=tuple(candidates), retrieval_query=row.get("retrieval_query") or "",
            reference=media("reference", ".mp4", required=False),
            reference_audio=media("reference_audio", ".wav", required=False),
            source=row.get("source") or "", source_url=row.get("source_url") or "",
            reference_source=row.get("reference_source") or "", reference_url=row.get("reference_url") or "",
            license=row.get("license") or "", license_url=row.get("license_url") or "",
            changes=row.get("changes") or "",
        ))
    for scene in examples:
        if missing := set(scene.candidates) - names:
            raise ValueError(f"{scene.name} refers to unknown candidates: {', '.join(sorted(missing))}.")
    return examples
