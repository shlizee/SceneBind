# Demo code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Create an upload directory containing only the Space code and notices."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .examples import BUNDLED_CATALOGS, load_examples

PACKAGE_FILES = ("pyproject.toml", "LICENSE")
DEMO_FILES = ("app.py", "example_media.py", "examples.py", "operations.py", "settings.py", "vocabularies.json")


def package_space(destination):
    repo = Path(__file__).resolve().parents[1]
    demo = repo / "demo"
    target = Path(destination).expanduser().resolve()
    if target.exists():
        raise FileExistsError("Choose a new output directory.")
    if target.is_relative_to(repo):
        raise ValueError("Stage the Space outside the release repository.")
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "space"
        stage.mkdir()
        for name in PACKAGE_FILES:
            shutil.copyfile(repo / name, stage / name)
        for path in sorted((repo / "scenebind").rglob("*")):
            include = path.suffix == ".py" or path.relative_to(repo).as_posix() in (
                "scenebind/_engine/LICENSE", "scenebind/_engine/README.md", "scenebind/_engine/CHANGES.md"
            )
            if path.is_file() and not path.is_symlink() and include:
                out = stage / path.relative_to(repo)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, out)
        (stage / "demo").mkdir()
        for name in DEMO_FILES:
            shutil.copyfile(demo / name, stage / "demo" / name)
        for catalog in BUNDLED_CATALOGS:
            assets = Path("assets") / catalog
            asset_source = demo / assets
            asset_target = stage / "demo" / assets
            asset_target.mkdir(parents=True)
            for name in ("README.md", "examples.json"):
                shutil.copyfile(asset_source / name, asset_target / name)
            for example in load_examples(asset_source):
                for path in map(Path, example.media_paths()):
                    relative = path.relative_to(asset_source)
                    staged_file = asset_target / relative
                    staged_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, staged_file)
        (stage / "third_party").mkdir()
        shutil.copyfile(repo / "third_party" / "fetch.py", stage / "third_party" / "fetch.py")
        shutil.copyfile(repo / "docs" / "HUB_SPACE_CARD.md", stage / "README.md")
        shutil.copyfile(demo / "space_entry.py", stage / "app.py")
        shutil.copyfile(demo / "requirements-space.txt", stage / "requirements.txt")
        shutil.copyfile(demo / "packages.txt", stage / "packages.txt")
        stage.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="New directory outside the release repository")
    print(package_space(parser.parse_args().output))
