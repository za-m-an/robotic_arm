"""Core typed dataclasses for the robotic arm grasp-learning system."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Pose:
    """3D pose consisting of Cartesian position (m) and orientation quaternion (x, y, z, w)."""

    position: FloatArray
    orientation: FloatArray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    )

    def __post_init__(self) -> None:
        pos = np.asarray(self.position, dtype=np.float64)
        ori = np.asarray(self.orientation, dtype=np.float64)
        if pos.shape != (3,):
            raise ValueError(f"Pose.position must have shape (3,), got {pos.shape}")
        if ori.shape != (4,):
            raise ValueError(f"Pose.orientation must have shape (4,), got {ori.shape}")
        if not np.all(np.isfinite(pos)):
            raise ValueError("Pose.position contains non-finite values")
        if not np.all(np.isfinite(ori)):
            raise ValueError("Pose.orientation contains non-finite values")
        object.__setattr__(self, "position", pos.copy())
        object.__setattr__(self, "orientation", ori.copy())


@dataclass(frozen=True)
class LidarReading:
    """Single measurement from a hand-mounted LiDAR sensor."""

    timestamp: float
    distance: float
    direction: FloatArray
    points: FloatArray | None = None

    def __post_init__(self) -> None:
        direction = np.asarray(self.direction, dtype=np.float64)
        if direction.shape != (3,):
            raise ValueError(f"LidarReading.direction must have shape (3,), got {direction.shape}")
        if not np.isfinite(self.timestamp) or not np.isfinite(self.distance):
            raise ValueError("LidarReading timestamp and distance must be finite")
        if self.distance < 0.0:
            raise ValueError(f"LidarReading.distance must be non-negative, got {self.distance}")
        if not np.all(np.isfinite(direction)):
            raise ValueError("LidarReading.direction contains non-finite values")
        norm = float(np.linalg.norm(direction))
        if norm <= 0.0:
            raise ValueError("LidarReading.direction must be a non-zero vector")
        object.__setattr__(self, "direction", (direction / norm).copy())
        if self.points is not None:
            pts = np.asarray(self.points, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 3:
                raise ValueError(f"LidarReading.points must have shape (N, 3), got {pts.shape}")
            object.__setattr__(self, "points", pts.copy())

    def without_points(self) -> LidarReading:
        """Return a copy with raw point cloud stripped for memory-bounded storage."""
        return LidarReading(
            timestamp=self.timestamp,
            distance=self.distance,
            direction=self.direction,
            points=None,
        )


@dataclass(frozen=True)
class GripResult:
    """Result of closing the robotic gripper."""

    success: bool
    gripper_width: float
    force: float
    message: str = ""


@dataclass(frozen=True)
class Attempt:
    """Record of a single grasp attempt and its observed error."""

    attempt_index: int
    arm_pose: Pose
    joint_angles: FloatArray
    lidar_reading: LidarReading
    object_estimate: FloatArray
    commanded_target: FloatArray
    actual_end_position: FloatArray
    success: bool
    error_vector: FloatArray
    timestamp: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "joint_angles", np.asarray(self.joint_angles, dtype=np.float64).copy()
        )
        object.__setattr__(self, "lidar_reading", self.lidar_reading.without_points())
        object.__setattr__(
            self, "object_estimate", np.asarray(self.object_estimate, dtype=np.float64).copy()
        )
        object.__setattr__(
            self, "commanded_target", np.asarray(self.commanded_target, dtype=np.float64).copy()
        )
        object.__setattr__(
            self,
            "actual_end_position",
            np.asarray(self.actual_end_position, dtype=np.float64).copy(),
        )
        object.__setattr__(
            self, "error_vector", np.asarray(self.error_vector, dtype=np.float64).copy()
        )
