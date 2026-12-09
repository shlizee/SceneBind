"""datasets/ — Self-contained dataset module for joint AVT training.

All dataset classes are copied here to avoid external project dependencies.
"""

from .mixed import build_datasets, joint_collate_fn, MixedSourceDataset

__all__ = ["build_datasets", "joint_collate_fn", "MixedSourceDataset"]
