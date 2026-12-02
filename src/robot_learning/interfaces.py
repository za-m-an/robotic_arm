"""Hardware abstraction interfaces for the robotic arm and hand-mounted LiDAR."""

from __future__ import annotations

from abc import ABC, abstractmethod

from robot_learning.types import FloatArray, GripResult, LidarReading, Pose


class ArmInterface(ABC):
    """Abstract interface for a robotic arm and its gripper."""

    @abstractmethod
    def get_joint_state(self) -> FloatArray:
        """Return the current joint angles in radians."""

    @abstractmethod
    def get_end_effector_pose(self) -> Pose:
        """Return the current end-effector pose in the arm base frame."""

    @abstractmethod
    def move_to(self, target_xyz: FloatArray) -> FloatArray:
        """Move the end-effector to `target_xyz` (m) and return the actual XYZ position."""

    @abstractmethod
    def close_gripper(self) -> GripResult:
        """Close the gripper and return grasp outcome telemetry."""


class LidarInterface(ABC):
    """Abstract interface for a hand-mounted LiDAR sensor."""

    @abstractmethod
    def measure(self) -> LidarReading:
        """Take a single LiDAR measurement relative to the current sensor frame."""
