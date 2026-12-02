"""Hybrid corrector: online constant-bias estimator plus GP residual model."""

from __future__ import annotations

import numpy as np

from robot_learning.config import CorrectorConfig
from robot_learning.corrector.base import Corrector, observed_correction_from_attempt
from robot_learning.corrector.bias import BiasCorrector
from robot_learning.corrector.gp import GPCorrector
from robot_learning.types import Attempt, FloatArray


class HybridCorrector(Corrector):
    """Combines fast 1-shot bias estimation with a GP over position-dependent residuals.

    - Uses bias-only when fewer than `gp_min_samples` (default 5) samples are available.
    - When predictive uncertainty is high (far from observed data), smoothly shrinks the
      GP residual toward zero so predictions fall back to the constant bias estimate.
    """

    def __init__(
        self,
        config: CorrectorConfig,
        max_buffer_size: int = 200,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.bias = BiasCorrector(config)
        self.gp = GPCorrector(config, max_buffer_size=max_buffer_size, seed=seed)
        self._raw_positions: list[FloatArray] = []
        self._raw_targets: list[FloatArray] = []
        self._max_buffer_size = max_buffer_size

    @property
    def sample_count(self) -> int:
        """Number of updates applied."""
        return self.bias.sample_count

    def predict(self, position: FloatArray) -> FloatArray:
        bias_pred = self.bias.predict(position)
        if self.sample_count < self.config.gp_min_samples:
            return bias_pred

        res_mean, res_std = self.gp.predict_raw(position)
        scale = self.config.gp_uncertainty_shrink_scale
        weight = 1.0 / (1.0 + (res_std / scale) ** 2)
        combined: FloatArray = bias_pred + weight * res_mean
        return combined

    def update(self, attempt: Attempt) -> None:
        target = observed_correction_from_attempt(attempt)
        if not (np.all(np.isfinite(attempt.object_estimate)) and np.all(np.isfinite(target))):
            return

        self.bias.update(attempt)
        if len(self._raw_positions) >= self._max_buffer_size:
            self._raw_positions.pop(0)
            self._raw_targets.pop(0)
        self._raw_positions.append(attempt.object_estimate.copy())
        self._raw_targets.append(target.copy())

        # Recompute residuals relative to the latest bias estimate so the GP models
        # only the remaining position-dependent distortion.
        current_bias = self.bias.predict(attempt.object_estimate)
        self.gp.reset()
        for pos, tgt in zip(self._raw_positions, self._raw_targets, strict=True):
            self.gp.update_target(pos, tgt - current_bias)

    def uncertainty(self, position: FloatArray) -> FloatArray:
        bias_std = self.bias.uncertainty(position)
        if self.sample_count < self.config.gp_min_samples:
            return bias_std
        _, res_std = self.gp.predict_raw(position)
        combined: FloatArray = np.sqrt(bias_std**2 + res_std**2)
        return combined

    def reset(self) -> None:
        self.bias.reset()
        self.gp.reset()
        self._raw_positions.clear()
        self._raw_targets.clear()
