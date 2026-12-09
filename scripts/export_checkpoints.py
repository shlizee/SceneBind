# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Export the four paper checkpoints without the frozen upstream M2D tensors."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from scenebind import SceneBind
from scenebind.checkpoints import LEGACY_UNUSED, M2D_PREFIX, RELEASE_FORMAT, file_sha256

VARIANTS = (
    ("scenebind_10slot_ground", "ground", 10),
    ("scenebind_10slot_ft", "retrieval_ft", 10),
    ("scenebind_ground", "ground_50slot", 50),
    ("scenebind_ft", "retrieval_ft_50slot", 50),
)
ARCHITECTURE = ("n_slots", "n_sem_layers", "n_spa_layers", "audio_proj_num_blocks")


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def _verify_frozen(state, base):
    frozen = {key[len(M2D_PREFIX):]: value for key, value in state.items()
              if key.startswith(M2D_PREFIX)}
    if frozen.keys() != base.keys():
        raise ValueError("Frozen M2D state keys differ from the approved base")
    for name, tensor in frozen.items():
        if tensor.dtype != base[name].dtype or not torch.equal(tensor, base[name]):
            raise ValueError(f"Frozen M2D tensor differs from the approved base: {name}")
    return len(frozen)


def export_models(sources, output, m2d_source, m2d_weights):
    root = Path(output)
    if root.exists():
        raise FileExistsError(root)
    source = Path(sources)
    # Construct the unmodified upstream M2D encoder once for an exact tensor comparison.
    module_path = str(Path(m2d_source).resolve() / "examples")
    if not (Path(module_path) / "portable_m2d.py").is_file():
        raise FileNotFoundError("The approved checkout must contain examples/portable_m2d.py")
    sys.path.insert(0, module_path)
    from portable_m2d import PortableM2D

    m2d_weights = Path(m2d_weights).resolve(strict=True)
    base = PortableM2D(str(m2d_weights), flat_features=True).state_dict()
    base_hash = file_sha256(m2d_weights)

    with TemporaryDirectory(dir=root.parent) as temporary:
        stage = Path(temporary) / "model"
        stage.mkdir()
        versions = []
        for historical_name, public_name, slots in VARIANTS:
            folder = source / historical_name
            settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            if settings["n_slots"] != slots or settings.get("use_text_adapter"):
                raise ValueError(f"Unexpected architecture in {historical_name}")
            model_file = folder / "latest.pt"
            payload = torch.load(model_file, weights_only=True, map_location="cpu", mmap=True)
            state = payload["model_state_dict"]
            removed = _verify_frozen(state, base)
            weights = {key: value.detach().clone() for key, value in state.items()
                       if not key.startswith((M2D_PREFIX, *LEGACY_UNUSED))}
            release = stage / public_name
            release.mkdir()
            config = {key: settings[key] for key in ARCHITECTURE if key in settings}
            config.update(checkpoint_format=RELEASE_FORMAT, m2d_base_sha256=base_hash)
            write_json(release / "config.json", config)
            torch.save({"model_state_dict": weights}, release / "latest.pt")

            # Loading with the released API verifies absence of missing or unexpected tensors.
            restored = SceneBind.from_checkpoint(
                release, m2d_source=m2d_source, m2d_weights=m2d_weights, device="cpu",
            )
            del restored
            versions.append({
                "directory": public_name, "slots": slots, "removed_m2d_tensors": removed,
                "source_sha256": file_sha256(model_file),
                "weights_sha256": file_sha256(release / "latest.pt"),
                "config_sha256": file_sha256(release / "config.json"),
                "bytes": (release / "latest.pt").stat().st_size,
            })
            print(f"Verified {public_name}", flush=True)
        write_json(stage / "manifest.json", {"m2d_base_sha256": base_hash, "variants": versions})
        repo_root = Path(__file__).resolve().parents[1]
        card = repo_root / "docs" / "HUB_MODEL_CARD.md"
        (stage / "README.md").write_bytes(card.read_bytes())
        (stage / "LICENSE").write_bytes((repo_root / "LICENSE").read_bytes())
        stage.rename(root)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--m2d-source", required=True)
    parser.add_argument("--m2d-weights", required=True)
    args = parser.parse_args()
    export_models(args.source, args.output, args.m2d_source, args.m2d_weights)
