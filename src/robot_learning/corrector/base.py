"""Abstract base class for online grasp error correctors."""

from __future__ import annotations

from abc import ABC, abstractmethod

from robot_learning.types import Attempt, FloatArray


def observed_correction_from_attempt(attempt: Attempt) -> FloatArray:
    """Compute the target position correction implied by an Attempt.

    Given `commanded_target = object_estimate + applied_offset` and
    `error_vector = actual_end_position - object_position`, the true systematic
    compensation needed at `object_estimate` is:
        applied_offset - error_vector = (commanded_target - object_estimate) - error_vector.
    """
    applied_offset = attempt.commanded_target - attempt.object_estimate
    return applied_offset - attempt.error_vector


class Corrector(ABC):
    """Interface for online position-correction models."""

    @abstractmethod
    def predict(self, position: FloatArray) -> FloatArray:
        """Predict the 3D offset (m) to add to an estimated object position."""

    @abstractmethod
    def update(self, attempt: Attempt) -> None:
        """Update the corrector online from a completed grasp attempt."""

    @abstractmethod
    def uncertainty(self, position: FloatArray) -> FloatArray:
        """Return per-axis predictive standard deviation (m) at `position`."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all learned state."""
