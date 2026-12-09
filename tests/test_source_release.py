# Test code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression checks for the filename clock and view join used by release tables."""

import pytest

from scripts.build_source_release import source_row


@pytest.mark.parametrize("suffix,view_id", [("", ""), ("_0", "view"), ("_0_cam_az-16_el10", "view"),
                                           ("_obj0_slot_az10_el2", "view")])
def test_source_row_preserves_id_and_absolute_window(suffix, view_id):
    stem = f"_abc-d_ef01_80{suffix}"
    media = {"image_path": f"Image/{stem}.jpg", "audio_path": f"Audio/{stem}.wav"}
    clip = {"video_id": "_abc-d_ef01", "abs_timestamp": 80, "audio_start": 80, "audio_end": 82,
            "clip_start": 75, "clip_end": 85, "window_start": 5, "window_end": 7}
    result = source_row(clip, media, "sample", view_id)
    assert (result["youtube_id"], result["start"], result["end"]) == ("_abc-d_ef01", 80, 82)
    assert result["view_id"] == view_id
    with pytest.raises(ValueError, match="disagrees"):
        source_row({**clip, "audio_end": 85}, media, "sample", view_id)
    with pytest.raises(ValueError, match="inconsistent"):
        source_row(clip, {**media, "audio_path": "Audio/other.wav"}, "sample", view_id)


def test_index_can_select_all_views_of_one_window(tmp_path, monkeypatch):
    import csv
    import json
    import sys

    from data import reproduce

    sources = tmp_path / "sources"
    sources.mkdir()
    for directory in ("Image", "Audio"):
        (tmp_path / directory).mkdir()
    table = sources / "sphere360_val.csv"
    with table.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "view_id", "image_name", "audio_name"])
        for sample, view in [("a", "first"), ("b", "second"), ("b", "third")]:
            writer.writerow([sample, view, view + ".jpg", view + ".wav"])
            (tmp_path / "Image" / (view + ".jpg")).touch()
            (tmp_path / "Audio" / (view + ".wav")).touch()
    args = ["reproduce.py", "index", "sphere360", "val", "--data-root", str(tmp_path),
            "--output", str(tmp_path), "--media-root", str(tmp_path), "--sample-id"]
    monkeypatch.setattr(sys, "argv", [*args, "b"])
    assert not reproduce.main()
    dest = tmp_path / "sphere360_val_index.json"
    assert set(json.loads(dest.read_text())) == {"second", "third"}
    monkeypatch.setattr(sys, "argv", [*args, "absent"])
    with pytest.raises(SystemExit) as exc:
        reproduce.main()
    assert exc.value.code == 2
    assert set(json.loads(dest.read_text())) == {"second", "third"}
