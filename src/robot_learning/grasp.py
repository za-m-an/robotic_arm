"""Grasp success evaluation utilities."""

from __future__ import annotations

import numpy as np

from robot_learning.types import FloatArray, GripResult


def is_within_tolerance(
    gripper_xyz: FloatArray, object_xyz: FloatArray, tolerance: float
) -> bool:
    """Return True if Euclidean distance between gripper and object is below `tolerance`."""
    dist = float(np.linalg.norm(gripper_xyz - object_xyz))
    return dist < tolerance


def evaluate_grasp(grip_result: GripResult) -> bool:
    """Evaluate grasp success from gripper telemetry (success flag, width, and force)."""
    return (
        bool(grip_result.success)
        and float(grip_result.gripper_width) > 0.0
        and float(grip_result.force) > 0.0
    )
