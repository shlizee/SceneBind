"""models/ — Joint AVT model wrapper split into focused submodules.

All model architecture code is self-contained here (no external project imports).
Only runtime dependency: M2D checkpoint path and open_clip pip package.
"""

from .build import build_model
from .freeze import freeze_scratch_setup
from .joint_avt import JointAVTModel

__all__ = ["JointAVTModel", "build_model", "freeze_scratch_setup"]
