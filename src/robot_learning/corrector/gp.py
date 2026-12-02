"""Gaussian Process corrector for position-dependent grasp errors."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from robot_learning.config import CorrectorConfig
from robot_learning.corrector.base import Corrector, observed_correction_from_attempt
from robot_learning.experience import ExperienceBuffer
from robot_learning.types import Attempt, FloatArray


class GPCorrector(Corrector):
    """Gaussian Process corrector trained on a bounded experience buffer."""

    def __init__(
        self,
        config: CorrectorConfig,
        max_buffer_size: int = 200,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.seed = seed
        self._buffer = ExperienceBuffer(max_size=max_buffer_size)
        self._positions: list[FloatArray] = []
        self._targets: list[FloatArray] = []
        self._models: list[GaussianProcessRegressor] | None = None
        self._dirty: bool = False
        self._prior_std: float = 0.05
        self._fit_count: int = 0
        self._cached_kernels: list[object] | None = None

    @property
    def sample_count(self) -> int:
        """Number of samples currently in the bounded buffer."""
        return len(self._positions)

    def _fit_if_needed(self) -> None:
        if not self._dirty or not self._positions:
            return
        x_train = np.vstack(self._positions)
        y_train = np.vstack(self._targets)

        # Re-optimize hyperparameters periodically; reuse fitted kernels in between
        # so online updates remain fast on low-resource hardware.
        reoptimize = self._cached_kernels is None or len(self._positions) < 25 or (
            self._fit_count % 25 == 0
        )

        models: list[GaussianProcessRegressor] = []
        new_kernels: list[object] = []
        for axis in range(3):
            if reoptimize or self._cached_kernels is None:
                kernel = ConstantKernel(1e-3, (1e-6, 1e-1)) * RBF(
                    length_scale=self.config.gp_length_scale,
                    length_scale_bounds=(0.02, 2.0),
                ) + WhiteKernel(
                    noise_level=self.config.gp_noise_level,
                    noise_level_bounds=(1e-8, 1e-2),
                )
                optimizer: str | None = "fmin_l_bfgs_b"
            else:
                kernel = self._cached_kernels[axis]
                optimizer = None

            gpr = GaussianProcessRegressor(
                kernel=kernel,
                optimizer=optimizer,
                n_restarts_optimizer=0,
                random_state=self.seed + axis,
                normalize_y=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gpr.fit(x_train, y_train[:, axis])
            models.append(gpr)
            new_kernels.append(gpr.kernel_)
        self._models = models
        self._cached_kernels = new_kernels
        self._fit_count += 1
        self._dirty = False

    def predict_raw(self, position: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return raw (unshrunk) GP mean and std per axis at `position`."""
        pos = np.asarray(position, dtype=np.float64).reshape(1, 3)
        if not self._positions:
            return np.zeros(3, dtype=np.float64), np.full(3, self._prior_std, dtype=np.float64)

        self._fit_if_needed()
        assert self._models is not None
        mean = np.zeros(3, dtype=np.float64)
        std = np.zeros(3, dtype=np.float64)
        for axis, model in enumerate(self._models):
            m, s = model.predict(pos, return_std=True)
            mean[axis] = float(m[0])
            std[axis] = max(float(s[0]), 1e-9)
        return mean, std

    def predict(self, position: FloatArray) -> FloatArray:
        """Predict correction, shrinking toward zero when predictive uncertainty is high."""
        mean, std = self.predict_raw(position)
        if not self._positions:
            return mean
        scale = self.config.gp_uncertainty_shrink_scale
        shrink = 1.0 / (1.0 + (std / scale) ** 2)
        result: FloatArray = shrink * mean
        return result

    def update(self, attempt: Attempt) -> None:
        target = observed_correction_from_attempt(attempt)
        self.update_target(attempt.object_estimate, target, attempt=attempt)

    def update_target(
        self,
        position: FloatArray,
        target: FloatArray,
        attempt: Attempt | None = None,
    ) -> None:
        """Update GP training data with an explicit `(position, target)` pair."""
        pos = np.asarray(position, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(tgt))):
            return
        if attempt is not None:
            self._buffer.add(attempt)
        if len(self._positions) >= self._buffer.max_size:
            self._positions.pop(0)
            self._targets.pop(0)
        self._positions.append(pos.copy())
        self._targets.append(tgt.copy())
        self._dirty = True

    def uncertainty(self, position: FloatArray) -> FloatArray:
        _, std = self.predict_raw(position)
        return std

    def replace_all_targets(
        self, positions: list[FloatArray], targets: list[FloatArray]
    ) -> None:
        """Replace training points while preserving cached kernel hyperparameters."""
        self._positions = [p.copy() for p in positions[-self._buffer.max_size :]]
        self._targets = [t.copy() for t in targets[-self._buffer.max_size :]]
        self._dirty = True

    def reset(self) -> None:
        self._buffer.clear()
        self._positions.clear()
        self._targets.clear()
        self._models = None
        self._dirty = False
        self._cached_kernels = None
        self._fit_count = 0
