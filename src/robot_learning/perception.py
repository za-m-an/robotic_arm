"""LiDAR perception: sensor-to-arm transform and median-filtered object localization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from robot_learning.config import PerceptionConfig
from robot_learning.interfaces import LidarInterface
from robot_learning.types import FloatArray, LidarReading, Pose


class LidarPerception:
    """Converts hand-mounted LiDAR readings into object coordinates in the arm frame."""

    def __init__(self, config: PerceptionConfig) -> None:
        self.config = config
        self._rotation = np.asarray(config.sensor_to_arm_rotation, dtype=np.float64)
        self._translation = np.asarray(config.sensor_to_arm_translation, dtype=np.float64)

    def reading_to_arm_relative(self, reading: LidarReading) -> FloatArray:
        """Transform a single LiDAR reading into a relative vector in the arm frame."""
        if not np.isfinite(reading.distance) or reading.distance > self.config.max_lidar_range:
            raise ValueError(
                f"LiDAR reading distance {reading.distance} exceeds max range "
                f"{self.config.max_lidar_range}"
            )
        vec_sensor = reading.distance * reading.direction
        vec_arm: FloatArray = self._rotation @ vec_sensor + self._translation
        if not np.all(np.isfinite(vec_arm)):
            raise ValueError("Transformed LiDAR vector contains non-finite values")
        return vec_arm

    def readings_to_relative_arm(
        self, readings: Sequence[LidarReading]
    ) -> tuple[FloatArray, LidarReading]:
        """Filter outliers via component-wise median over repeated LiDAR readings."""
        if not readings:
            raise ValueError("At least one LidarReading is required")

        valid_vectors: list[FloatArray] = []
        valid_readings: list[LidarReading] = []
        for r in readings:
            if np.isfinite(r.distance) and 0.0 <= r.distance <= self.config.max_lidar_range:
                valid_vectors.append(self.reading_to_arm_relative(r))
                valid_readings.append(r)

        if not valid_vectors:
            raise ValueError("All LiDAR readings were invalid or out of range")

        stacked = np.vstack(valid_vectors)
        median_vec: FloatArray = np.median(stacked, axis=0)
        rep_dist = float(np.linalg.norm(median_vec))
        rep_dir = (
            median_vec / rep_dist
            if rep_dist > 1e-12
            else valid_readings[0].direction.copy()
        )
        representative = LidarReading(
            timestamp=valid_readings[-1].timestamp,
            distance=rep_dist,
            direction=rep_dir,
            points=None,
        )
        return median_vec, representative

    def measure_relative_vector(self, lidar: LidarInterface) -> tuple[FloatArray, LidarReading]:
        """Collect `num_readings` samples from LiDAR and return median-filtered relative XYZ."""
        readings = [lidar.measure() for _ in range(self.config.num_readings)]
        return self.readings_to_relative_arm(readings)

    def estimate_object_position(
        self, arm_pose: Pose, lidar: LidarInterface
    ) -> tuple[FloatArray, LidarReading]:
        """Estimate the object's XYZ position in the arm base frame."""
        rel_arm, rep_reading = self.measure_relative_vector(lidar)
        estimate: FloatArray = arm_pose.position + rel_arm
        if not np.all(np.isfinite(estimate)):
            raise ValueError("Estimated object position contains non-finite values")
        return estimate, rep_reading
