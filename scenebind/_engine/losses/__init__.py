"""losses/ — Unified loss module, split into focused submodules."""

from .contrastive import crossmodal_slot_losses_with_text
from .joint import JointLoss
from .matching import hungarian_match_gt, hungarian_match_semantic, slot_nms

__all__ = [
    "JointLoss",
    "hungarian_match_gt",
    "hungarian_match_semantic",
    "slot_nms",
    "crossmodal_slot_losses_with_text",
]
