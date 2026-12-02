"""Memory-bounded FIFO experience buffer with JSON persistence."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from robot_learning.types import Attempt, LidarReading, Pose


class ExperienceBuffer:
    """Bounded FIFO buffer storing grasp attempts without raw point clouds."""

    def __init__(self, max_size: int = 200) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self.max_size = max_size
        self._buffer: deque[Attempt] = deque(maxlen=max_size)

    def __len__(self) -> int:
        return len(self._buffer)

    def add(self, attempt: Attempt) -> None:
        """Append an attempt, evicting the oldest if at capacity."""
        self._buffer.append(attempt)

    def get_all(self) -> list[Attempt]:
        """Return all stored attempts in chronological order."""
        return list(self._buffer)

    def clear(self) -> None:
        """Remove all attempts from the buffer."""
        self._buffer.clear()

    def save_json(self, path: str | Path) -> None:
        """Serialize the experience buffer to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "max_size": self.max_size,
            "attempts": [_attempt_to_dict(a) for a in self._buffer],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> ExperienceBuffer:
        """Load an experience buffer from a JSON file."""
        in_path = Path(path)
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        buf = cls(max_size=int(raw["max_size"]))
        for item in raw["attempts"]:
            buf.add(_dict_to_attempt(item))
        return buf


def _attempt_to_dict(attempt: Attempt) -> dict[str, Any]:
    return {
        "attempt_index": attempt.attempt_index,
        "arm_pose": {
            "position": attempt.arm_pose.position.tolist(),
            "orientation": attempt.arm_pose.orientation.tolist(),
        },
        "joint_angles": attempt.joint_angles.tolist(),
        "lidar_reading": {
            "timestamp": attempt.lidar_reading.timestamp,
            "distance": attempt.lidar_reading.distance,
            "direction": attempt.lidar_reading.direction.tolist(),
        },
        "object_estimate": attempt.object_estimate.tolist(),
        "commanded_target": attempt.commanded_target.tolist(),
        "actual_end_position": attempt.actual_end_position.tolist(),
        "success": attempt.success,
        "error_vector": attempt.error_vector.tolist(),
        "timestamp": attempt.timestamp,
    }


def _dict_to_attempt(data: dict[str, Any]) -> Attempt:
    pose = Pose(
        position=np.asarray(data["arm_pose"]["position"], dtype=np.float64),
        orientation=np.asarray(data["arm_pose"]["orientation"], dtype=np.float64),
    )
    lidar = LidarReading(
        timestamp=float(data["lidar_reading"]["timestamp"]),
        distance=float(data["lidar_reading"]["distance"]),
        direction=np.asarray(data["lidar_reading"]["direction"], dtype=np.float64),
        points=None,
    )
    return Attempt(
        attempt_index=int(data["attempt_index"]),
        arm_pose=pose,
        joint_angles=np.asarray(data["joint_angles"], dtype=np.float64),
        lidar_reading=lidar,
        object_estimate=np.asarray(data["object_estimate"], dtype=np.float64),
        commanded_target=np.asarray(data["commanded_target"], dtype=np.float64),
        actual_end_position=np.asarray(data["actual_end_position"], dtype=np.float64),
        success=bool(data["success"]),
        error_vector=np.asarray(data["error_vector"], dtype=np.float64),
        timestamp=float(data["timestamp"]),
    )
