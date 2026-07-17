"""
FBG-PhysNet model package.

I expose the integrated physics-informed dual-branch RWKV-7 model used in our
single-fibre battery observability study. The historical class name DynOpticRWKV
is retained so published checkpoints load without remapping.
"""

from .dynoptic_rwkv import DynOpticRWKV
from .physics_loss import PhysicsLoss
from .fbg_optical_model import FBGOpticalModel

__all__ = ["DynOpticRWKV", "PhysicsLoss", "FBGOpticalModel"]
