"""Kalman-style / recursive least squares online constant-bias corrector."""

from __future__ import annotations

import numpy as np

from robot_learning.config import CorrectorConfig
from robot_learning.corrector.base import Corrector, observed_correction_from_attempt
from robot_learning.types import Attempt, FloatArray


class BiasCorrector(Corrector):
    """Online 3D constant-bias estimator using scalar-per-axis Kalman filtering.

    Learns from as little as one failed attempt by starting with a high initial
    variance relative to the measurement noise.
    """

    def __init__(self, config: CorrectorConfig) -> None:
        self.config = config
        self._mean: FloatArray = np.zeros(3, dtype=np.float64)
        self._variance: FloatArray = np.full(
            3, config.bias_initial_variance, dtype=np.float64
        )
        self._count: int = 0

    @property
    def sample_count(self) -> int:
        """Number of updates applied."""
        return self._count

    def predict(self, position: FloatArray) -> FloatArray:
        _ = position
        out: FloatArray = self._mean.copy()
        return out

    def update(self, attempt: Attempt) -> None:
        measurement = observed_correction_from_attempt(attempt)
        if not np.all(np.isfinite(measurement)):
            return

        p_pred = self._variance + self.config.bias_process_noise
        gain = p_pred / (p_pred + self.config.bias_measurement_noise)
        self._mean = self._mean + gain * (measurement - self._mean)
        self._variance = (1.0 - gain) * p_pred
        self._count += 1

    def uncertainty(self, position: FloatArray) -> FloatArray:
        _ = position
        std: FloatArray = np.sqrt(self._variance)
        return std

    def reset(self) -> None:
        self._mean = np.zeros(3, dtype=np.float64)
        self._variance = np.full(3, self.config.bias_initial_variance, dtype=np.float64)
        self._count = 0
