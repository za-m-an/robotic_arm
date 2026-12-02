"""Motion planning, workspace/safety checks, and 3-DOF arm kinematics."""

from __future__ import annotations

import math

import numpy as np

from robot_learning.config import ArmConfig, SafetyConfig
from robot_learning.types import FloatArray


class UnreachableTargetError(ValueError):
    """Raised when a target position lies outside the kinematic reach of the arm."""


class SafetyViolationError(ValueError):
    """Raised when a target position violates safety constraints."""


class ArmKinematics:
    """3-DOF articulated robotic arm kinematics (base yaw, shoulder pitch, elbow pitch)."""

    def __init__(self, arm_config: ArmConfig, safety_config: SafetyConfig) -> None:
        self.arm_config = arm_config
        self.safety_config = safety_config
        self.shoulder_z = arm_config.base_height + arm_config.link1_length
        self.l2 = arm_config.link2_length
        self.l3 = arm_config.link3_length

    def forward_kinematics(self, joint_angles: FloatArray) -> FloatArray:
        """Compute end-effector XYZ position from joint angles [q0, q1, q2] in radians."""
        q = np.asarray(joint_angles, dtype=np.float64)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError(f"joint_angles must be a finite 3-vector, got {q!r}")
        q0, q1, q2 = float(q[0]), float(q[1]), float(q[2])
        r = self.l2 * math.cos(q1) + self.l3 * math.cos(q1 + q2)
        x = r * math.cos(q0)
        y = r * math.sin(q0)
        z = self.shoulder_z + self.l2 * math.sin(q1) + self.l3 * math.sin(q1 + q2)
        return np.array([x, y, z], dtype=np.float64)

    def is_reachable(self, target_xyz: FloatArray) -> bool:
        """Return True if `target_xyz` is within the arm's kinematic reach."""
        target = np.asarray(target_xyz, dtype=np.float64)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            return False
        r = math.hypot(float(target[0]), float(target[1]))
        dz = float(target[2]) - self.shoulder_z
        dist = math.hypot(r, dz)
        min_reach = abs(self.l2 - self.l3)
        max_reach = self.l2 + self.l3
        return min_reach - 1e-9 <= dist <= max_reach + 1e-9

    def inverse_kinematics(self, target_xyz: FloatArray) -> FloatArray:
        """Solve analytic 3-DOF inverse kinematics for `target_xyz`."""
        target = np.asarray(target_xyz, dtype=np.float64)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise SafetyViolationError("target_xyz must be a finite 3-vector")
        if not self.is_reachable(target):
            raise UnreachableTargetError(
                f"Target {target.tolist()} is outside arm kinematic reach "
                f"[{abs(self.l2 - self.l3):.3f}, {self.l2 + self.l3:.3f}] m"
            )

        x, y, z = float(target[0]), float(target[1]), float(target[2])
        q0 = math.atan2(y, x)
        r = math.hypot(x, y)
        dz = z - self.shoulder_z
        d2 = r * r + dz * dz
        cos_q2 = (d2 - self.l2 * self.l2 - self.l3 * self.l3) / (2.0 * self.l2 * self.l3)
        cos_q2 = max(-1.0, min(1.0, cos_q2))
        q2 = -math.acos(cos_q2)
        q1 = math.atan2(dz, r) - math.atan2(
            self.l3 * math.sin(q2), self.l2 + self.l3 * math.cos(q2)
        )
        return np.array([q0, q1, q2], dtype=np.float64)


class MotionPlanner:
    """Validates safety bounds and computes joint-space targets."""

    def __init__(self, arm_config: ArmConfig, safety_config: SafetyConfig) -> None:
        self.arm_config = arm_config
        self.safety_config = safety_config
        self.kinematics = ArmKinematics(arm_config, safety_config)
        self._ws_min = np.asarray(safety_config.workspace_min, dtype=np.float64)
        self._ws_max = np.asarray(safety_config.workspace_max, dtype=np.float64)

    def validate_target(
        self, target_xyz: FloatArray, current_xyz: FloatArray | None = None
    ) -> FloatArray:
        """Validate finiteness, workspace bounds, step size, and kinematic reachability."""
        target = np.asarray(target_xyz, dtype=np.float64)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise SafetyViolationError("Target position contains non-finite values")

        if np.any(target < self._ws_min) or np.any(target > self._ws_max):
            raise SafetyViolationError(
                f"Target {target.tolist()} outside safety workspace "
                f"[{self._ws_min.tolist()}, {self._ws_max.tolist()}]"
            )

        if current_xyz is not None:
            curr = np.asarray(current_xyz, dtype=np.float64)
            if curr.shape != (3,) or not np.all(np.isfinite(curr)):
                raise SafetyViolationError("Current position contains non-finite values")
            step = float(np.linalg.norm(target - curr))
            if step > self.safety_config.max_step_size:
                raise SafetyViolationError(
                    f"Step size {step:.4f} m exceeds max_step_size "
                    f"{self.safety_config.max_step_size:.4f} m"
                )

        if not self.kinematics.is_reachable(target):
            raise UnreachableTargetError(f"Target {target.tolist()} is unreachable")

        out: FloatArray = target.copy()
        return out

    def plan(self, target_xyz: FloatArray, current_xyz: FloatArray | None = None) -> FloatArray:
        """Validate `target_xyz` and return the corresponding joint-angle solution."""
        validated = self.validate_target(target_xyz, current_xyz=current_xyz)
        return self.kinematics.inverse_kinematics(validated)
