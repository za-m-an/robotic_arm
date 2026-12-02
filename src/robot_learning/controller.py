"""Grasp retry controller orchestrating perception, correction, planning, and safety."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from robot_learning.config import AppConfig
from robot_learning.corrector.base import Corrector
from robot_learning.experience import ExperienceBuffer
from robot_learning.grasp import evaluate_grasp
from robot_learning.interfaces import ArmInterface, LidarInterface
from robot_learning.perception import LidarPerception
from robot_learning.planner import MotionPlanner, SafetyViolationError
from robot_learning.types import Attempt, FloatArray


def clamp_correction(correction: FloatArray, max_magnitude: float) -> FloatArray:
    """Clamp a 3D correction vector's Euclidean norm to `max_magnitude`."""
    corr = np.asarray(correction, dtype=np.float64)
    if corr.shape != (3,) or not np.all(np.isfinite(corr)):
        raise SafetyViolationError("Correction vector contains non-finite values")
    norm = float(np.linalg.norm(corr))
    if norm > max_magnitude and norm > 0.0:
        scaled: FloatArray = corr * (max_magnitude / norm)
        return scaled
    out: FloatArray = corr.copy()
    return out


@dataclass(frozen=True)
class EpisodeOutcome:
    """Result of running one grasp episode."""

    success: bool
    attempts: list[Attempt]
    aborted: bool = False

    @property
    def attempts_to_success(self) -> int | None:
        """1-based attempt index of the first successful grasp, or None if failed."""
        for attempt in self.attempts:
            if attempt.success:
                return attempt.attempt_index
        return None


class GraspController:
    """Executes the measure -> estimate -> correct -> plan -> move -> grip -> update loop."""

    def __init__(
        self,
        config: AppConfig,
        arm: ArmInterface,
        lidar: LidarInterface,
        corrector: Corrector,
        experience: ExperienceBuffer | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.config = config
        self.arm = arm
        self.lidar = lidar
        self.corrector = corrector
        self.experience = (
            experience if experience is not None else ExperienceBuffer(config.experience.max_size)
        )
        self.perception = LidarPerception(config.perception)
        self.planner = MotionPlanner(config.arm, config.safety)
        self._stop_event = stop_event if stop_event is not None else threading.Event()

    def request_stop(self) -> None:
        """Signal the controller to abort the retry loop cleanly."""
        self._stop_event.set()

    def clear_stop(self) -> None:
        """Clear the stop flag."""
        self._stop_event.clear()

    def run_episode(self, max_attempts: int | None = None) -> EpisodeOutcome:
        """Run up to `max_attempts` grasp attempts on the current object."""
        limit = self.config.controller.max_attempts if max_attempts is None else max_attempts
        if limit < 1:
            raise ValueError(f"max_attempts must be >= 1, got {limit}")

        attempts: list[Attempt] = []
        for attempt_idx in range(1, limit + 1):
            if self._stop_event.is_set():
                return EpisodeOutcome(success=False, attempts=attempts, aborted=True)

            arm_pose = self.arm.get_end_effector_pose()
            joint_angles = self.arm.get_joint_state()
            object_estimate, rep_reading = self.perception.estimate_object_position(
                arm_pose, self.lidar
            )
            if not np.all(np.isfinite(object_estimate)):
                raise SafetyViolationError("Estimated object position is non-finite")

            # Acceptance criterion: Attempt 1 always uses zero correction.
            if attempt_idx == 1:
                raw_correction = np.zeros(3, dtype=np.float64)
            else:
                raw_correction = self.corrector.predict(object_estimate)

            correction = clamp_correction(raw_correction, self.config.safety.max_correction_m)
            commanded_target = object_estimate + correction

            # Safety + reachability + IK check before commanding the arm.
            _ = self.planner.plan(commanded_target, current_xyz=arm_pose.position)

            actual_xyz = self.arm.move_to(commanded_target)
            if not np.all(np.isfinite(actual_xyz)):
                raise SafetyViolationError("Arm returned non-finite end-effector position")

            grip_result = self.arm.close_gripper()
            success = evaluate_grasp(grip_result)

            if success:
                error_vector = np.zeros(3, dtype=np.float64)
            else:
                # Re-measure object relative to the gripper after the failed grasp.
                rel_after, _ = self.perception.measure_relative_vector(self.lidar)
                error_vector = -rel_after

            attempt = Attempt(
                attempt_index=attempt_idx,
                arm_pose=arm_pose,
                joint_angles=joint_angles,
                lidar_reading=rep_reading,
                object_estimate=object_estimate,
                commanded_target=commanded_target,
                actual_end_position=actual_xyz,
                success=success,
                error_vector=error_vector,
                timestamp=rep_reading.timestamp,
            )
            self.experience.add(attempt)
            attempts.append(attempt)

            if not success:
                self.corrector.update(attempt)
            else:
                return EpisodeOutcome(success=True, attempts=attempts, aborted=False)

        return EpisodeOutcome(success=False, attempts=attempts, aborted=False)
