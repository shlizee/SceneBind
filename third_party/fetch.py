# Upstream setup code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Fetch pinned SceneBind dependencies directly from their upstream providers."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


M2D_REPO = "https://github.com/nttcslab/m2d.git"
M2D_REVISION = "3d0c4de9447c404a8d3f9f37e04f53bc902e09b3"
M2D_BUNDLE = "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
M2D_ARCHIVE = f"https://github.com/nttcslab/m2d/releases/download/v0.5.0/{M2D_BUNDLE}.zip"
M2D_ARCHIVE_SHA256 = "fd193ae591720df7f1e27ed728ce127e0309b8bd427f0f4b3e5cd17d7ee5e1e1"
SIGLIP_REPO = "timm/ViT-SO400M-16-SigLIP2-256"
SIGLIP_REVISION = "8b4c2efdfd48e0d72644df99ed5dc20c110fc352"
SIGLIP_FILES = (
    "open_clip_config.json", "open_clip_model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json",
)


def fetch_siglip(local_dir=None):
    """Download the OpenCLIP snapshot and tokenizer at the tested revision."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        SIGLIP_REPO, revision=SIGLIP_REVISION, allow_patterns=SIGLIP_FILES,
        local_dir=local_dir, token=False,
    ))


def fetch_m2d(cache_dir=None):
    """Cache the pinned checkout and verified base weights for this runtime."""
    cache = Path(cache_dir).expanduser() if cache_dir else Path.home() / ".cache" / "scenebind"
    installed = cache / M2D_REVISION
    source = installed / "source"
    weights = installed / M2D_BUNDLE / "checkpoint-30.pth"
    if weights.is_file() and (source / "examples" / "portable_m2d.py").is_file():
        return source, weights

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temporary:
        temp = Path(temporary)
        checkout = temp / "m2d" / "source"
        checkout.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
        subprocess.run(
            ["git", "fetch", "-q", "--depth=1", M2D_REPO, M2D_REVISION],
            cwd=checkout, check=True,
        )
        subprocess.run(["git", "checkout", "-q", "--detach", "FETCH_HEAD"], cwd=checkout, check=True)
        archive = temp / "weights.zip"
        digest = hashlib.sha256()
        with urlopen(M2D_ARCHIVE, timeout=90) as response, archive.open("wb") as out:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != M2D_ARCHIVE_SHA256:
            raise RuntimeError("The official M2D archive did not match its published SHA-256.")
        target = temp / "m2d" / M2D_BUNDLE / weights.name
        target.parent.mkdir()
        with ZipFile(archive) as zipped:
            members = [name for name in zipped.namelist() if PurePosixPath(name).name == weights.name]
            if len(members) != 1:
                raise RuntimeError("The official M2D archive must contain exactly one checkpoint-30.pth.")
            with zipped.open(members[0]) as member, target.open("wb") as out:
                shutil.copyfileobj(member, out, length=1024 * 1024)
        (temp / "m2d").rename(installed)
    return source, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("local"))
    parser.add_argument("--siglip2", action="store_true", help="Download the Apache-2.0 SigLIP2 snapshot.")
    parser.add_argument("--m2d", action="store_true", help="Download M2D for authorized use under NTT's terms.")
    args = parser.parse_args()
    if not (args.siglip2 or args.m2d):
        parser.error("Select --siglip2, --m2d, or both.")
    if args.siglip2:
        print(f"SigLIP2 snapshot: {fetch_siglip(args.output_dir / 'siglip2')}")
    if args.m2d:
        source, weights = fetch_m2d(args.output_dir / "m2d")
        print(f"M2D source: {source}")
        print(f"M2D weights: {weights}")
