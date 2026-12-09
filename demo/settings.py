# Demo code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve local or revision-pinned model files for the SceneBind Space."""

from functools import lru_cache
import os
from pathlib import Path
import re

import torch

from scenebind import SceneBind

from third_party.fetch import fetch_m2d, fetch_siglip

ROLES = {"ground": "ground", "retrieval": "retrieval_ft"}


class SetupError(RuntimeError):
    """A missing or invalid administrator setting."""


def required(name):
    value = os.environ.get(name)
    if not value:
        raise SetupError(f"Set {name} in the Space settings.")
    return value


def ready_path(name, *, directory=False):
    path = Path(required(name)).expanduser()
    if not (path.is_dir() if directory else path.is_file()):
        raise SetupError(f"{name} does not point to an available {'directory' if directory else 'file'}.")
    return path


def snapshot(repo, revision, patterns):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))


def checkpoint(role):
    local = f"SCENEBIND_{role.upper()}_CHECKPOINT"
    if os.environ.get(local):
        folder = ready_path(local, directory=True)
    else:
        repo = required("SCENEBIND_MODEL_REPO")
        revision = required("SCENEBIND_MODEL_REVISION")
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise SetupError("SCENEBIND_MODEL_REVISION must be a full commit SHA.")
        subdir = os.environ.get(f"SCENEBIND_{role.upper()}_SUBDIR", ROLES[role])
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", subdir):
            raise SetupError("Configure a single checkpoint subdirectory name.")
        folder = snapshot(repo, revision, [f"{subdir}/latest.pt", f"{subdir}/config.json"]) / subdir
    if not all((folder / name).is_file() for name in ("latest.pt", "config.json")):
        raise SetupError(f"The {role} checkpoint requires latest.pt and config.json.")
    return folder


def device_name():
    setting = os.environ.get("SCENEBIND_DEVICE", "auto")
    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if setting == "cuda" and not torch.cuda.is_available():
        raise SetupError("SCENEBIND_DEVICE requests CUDA, but the runtime has no CUDA device.")
    if setting not in ("cpu", "cuda"):
        raise SetupError("SCENEBIND_DEVICE must be auto, cpu, or cuda.")
    return setting


@lru_cache(maxsize=1)
def _load(role):
    if os.environ.get("SCENEBIND_FETCH_M2D") == "1" and not (
        os.environ.get("SCENEBIND_M2D_SOURCE") or os.environ.get("SCENEBIND_M2D_WEIGHTS")
    ):
        source, weights = fetch_m2d()
    else:
        source = ready_path("SCENEBIND_M2D_SOURCE", directory=True)
        weights = ready_path("SCENEBIND_M2D_WEIGHTS")
    if not (source / "examples" / "portable_m2d.py").is_file():
        raise SetupError("SCENEBIND_M2D_SOURCE must be the approved upstream M2D checkout.")
    folder = checkpoint(role)
    siglip = ready_path("SCENEBIND_SIGLIP_SNAPSHOT", directory=True) if os.environ.get(
        "SCENEBIND_SIGLIP_SNAPSHOT"
    ) else fetch_siglip()
    return SceneBind.from_checkpoint(
        folder, m2d_source=source, m2d_weights=weights, siglip_snapshot=siglip, device=device_name(),
    )


def preload_models():
    """Prepare both checkpoints and their shared SigLIP encoder before ZeroGPU forks."""
    ground = _load("ground")
    retrieval = _load("retrieval")
    retrieval.backend.siglip = ground.backend.siglip
    return {"ground": ground, "retrieval": retrieval}


def model(role):
    # Keep only one model resident before acquiring the other checkpoint.
    global _loaded_role
    if role != _loaded_role:
        _load.cache_clear()
        _loaded_role = role
    return _load(role)


_loaded_role = None
