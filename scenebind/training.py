# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch the confirmed two-stage recipe with local prepared data."""

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

_ENGINE = Path(__file__).with_name("_engine") / "train.py"
_LOSS = {
    "w_sem": 1, "w_conf": 2, "w_spatial": 1,
    "w_av": 2, "w_clip_av": 2, "w_slot_av": 1, "w_batch_av": 0,
    "w_at": 1, "w_clip_at": 1, "w_slot_at": 1,
    "w_vt": 1, "w_clip_vt": 1, "w_slot_vt": 0.5,
    "w_xbatch_av": 2, "w_xbatch_at": 0.5, "w_xbatch_vt": 0.5,
    "w_text_sem": 0, "w_text_spa": 0, "w_dup_av": 0,
}


@dataclass(frozen=True)
class TrainingInputs:
    """Paths to the frozen data/cache layout consumed by the training engine."""

    binaural_media: str
    binaural_metadata: str
    binaural_features: str
    binaural_filters: str
    m2d_source: str
    m2d_weights: str
    alignment_weights: str
    output_dir: str
    audiocaps: str | None = None
    coco: str | None = None


def training_command(
    inputs: TrainingInputs, *, stage: int, n_slots: int = 50, devices: int = 8,
    seed: int = 42, workers: int = 8, stage1_checkpoint=None, epochs: int | None = None,
    global_batch: int | None = None,
) -> list[str]:
    """Construct an explicit single-node training command for either phase."""
    if stage not in (1, 2) or n_slots not in (10, 50) or devices < 1 or workers < 0:
        raise ValueError("Use stage 1 or 2, 10 or 50 slots, positive devices and nonnegative workers")
    stage1 = stage == 1
    batch = global_batch if global_batch is not None else (1024 if stage1 else 512)
    if batch < 1 or batch % devices:
        raise ValueError("Global batch size must be positive and divisible by devices")
    epochs = 30 if epochs is None else epochs
    if epochs < 1:
        raise ValueError("epochs must be positive")
    root = _path(inputs.output_dir)
    flags = {
        "mode": "joint", "n_slots": n_slots, "seed": seed,
        "data_dir": _path(inputs.binaural_media),
        "data_json_dir": _path(inputs.binaural_metadata),
        "data_feat_dir": _path(inputs.binaural_features),
        "m2d_ckpt": _path(inputs.m2d_weights),
        "m2d_module_path": _path(inputs.m2d_source) / "examples",
        "alignment_ckpt": _path(inputs.alignment_weights),
        "save_dir": root / f"stage{stage}",
        "w_ds_av": 2, "w_ds_audio": 0.5 if stage1 else 0,
        "w_ds_visual": 0.5 if stage1 else 0, "sampling_alpha": 0.5,
        "batch_size": batch // devices, "epochs": epochs,
        "lr": 1e-4 if stage1 else 5e-5,
        "warmup_steps": 200 if stage1 else 100,
        "num_workers": workers, "val_batch_size": 64, "val_num_workers": 1,
        "val_every": 50, "flipaug": 1, "xm_av_start": -1, "xm_txt_start": -1,
        **_LOSS,
    }
    if n_slots == 50:
        flags["max_gt_slots"] = 50
    if stage1:
        if not inputs.audiocaps or not inputs.coco:
            raise ValueError("Stage 1 requires AudioCaps and COCO inputs")
        flags.update(audiocaps_dir=_path(inputs.audiocaps), coco_dir=_path(inputs.coco))
    else:
        flags["load_ckpt"] = _path(stage1_checkpoint) if stage1_checkpoint else root / "stage1/latest.pt"

    launch = [sys.executable]
    if devices > 1:
        launch.extend(["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(devices)])
    command = [*launch, str(_ENGINE), "--freeze_alignment"]
    for name, value in flags.items():
        command.extend((f"--{name}", str(value)))
    return command


def train(inputs: TrainingInputs, *, stages=(1, 2), **options) -> dict[int, Path]:
    """Run the requested phases and return checkpoints after successful exits."""
    stages = tuple(stages)
    if stages not in ((1,), (2,), (1, 2)):
        raise ValueError("Run stage 1, stage 2, or both stages in order")
    output = _path(inputs.output_dir)
    commands = {
        stage: training_command(inputs, stage=stage, **options) for stage in stages
    }
    if options.get("stage1_checkpoint") and stages == (1, 2):
        raise ValueError("stage1_checkpoint is for a standalone stage 2 launch")
    for stage in stages:
        if (output / f"stage{stage}").exists():
            raise FileExistsError(f"Choose a fresh output directory for stage {stage}")
    _check_inputs(inputs, stage1=1 in stages)
    env = dict(
        os.environ,
        SCENEBIND_BINAURAL_FILTER_DIR=str(_path(inputs.binaural_filters)),
        BINAURAL_IGNORE_REPEAT_OVERLAP="1",
        BINAURAL_FILTER="0",
    )
    result = {}
    for stage, command in commands.items():
        if stage == 2:
            _require_file(Path(command[command.index("--load_ckpt") + 1]))
        subprocess.run(command, env=env, check=True)
        result[stage] = _require_file(output / f"stage{stage}/latest.pt")
    return result


def _path(value) -> Path:
    return Path(value).expanduser().resolve()


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required training input is missing: {path}")
    return path


def _check_inputs(inputs: TrainingInputs, *, stage1: bool) -> None:
    _require_file(_path(inputs.m2d_source) / "examples/portable_m2d.py")
    _require_file(_path(inputs.m2d_weights))
    _require_file(_path(inputs.alignment_weights))
    _require_visual_batches(_path(inputs.binaural_features))
    if stage1:
        _require_visual_batches(_path(inputs.coco) / "preprocessed_features")
    if not _path(inputs.binaural_media).is_dir():
        raise FileNotFoundError(f"Binaural media directory is missing: {inputs.binaural_media}")
    for split in ("train", "val"):
        _require_file(_path(inputs.binaural_metadata) / f"{split}.json")
        _require_file(
            _path(inputs.binaural_features) / "text_features" / f"{split}_text_features.pt"
        )
        _require_file(
            _path(inputs.binaural_filters) / f"{split}_cluster_spatial_modality_clip_ids.txt"
        )
        if stage1:
            _require_file(_path(inputs.audiocaps) / "text_embeddings" / f"{split}_text_embs.pt")
            _require_file(_path(inputs.coco) / f"{split}.json")
            _require_file(
                _path(inputs.coco) / "preprocessed_features/text_features" / f"{split}_text_features.pt"
            )


def _require_visual_batches(root: Path) -> None:
    for name in ("siglip2_trunk_features", "siglip2_trunk_features_flip"):
        if not any((root / name).glob("feat_batch_*.pt")):
            raise FileNotFoundError(f"Required SigLIP2 feature batches are missing: {root / name}")
