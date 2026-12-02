"""Pure-NumPy low-memory simulator for robotic arm grasping with hand-mounted LiDAR."""

from __future__ import annotations

import numpy as np

from robot_learning.config import AppConfig
from robot_learning.interfaces import ArmInterface, LidarInterface
from robot_learning.planner import ArmKinematics
from robot_learning.types import FloatArray, GripResult, LidarReading, Pose


class NumpySimWorld:
    """Shared world state for a pure-NumPy grasp episode.

    Note: `object_position` is ground truth for simulation, metrics, and tests only.
    It must NEVER be passed to the controller or corrector.
    """

    def __init__(self, config: AppConfig, seed: int | None = None) -> None:
        self.config = config
        effective_seed = config.seed if seed is None else seed
        self._rng = np.random.default_rng(effective_seed)
        self._kinematics = ArmKinematics(config.arm, config.safety)

        ws_min = np.asarray(config.sim.workspace_min, dtype=np.float64)
        ws_max = np.asarray(config.sim.workspace_max, dtype=np.float64)
        self._object_position: FloatArray = self._rng.uniform(ws_min, ws_max)

        self._home_position = np.asarray(config.sim.home_position, dtype=np.float64)
        self._ee_position: FloatArray = self._home_position.copy()
        self._joint_angles: FloatArray = self._kinematics.inverse_kinematics(self._ee_position)
        self._sim_time: float = 0.0

        self._cal_offset = np.asarray(config.sim.calibration_offset, dtype=np.float64)
        self._scale_ref = np.asarray(config.sim.scale_reference, dtype=np.float64)
        self._r_sensor_to_arm = np.asarray(
            config.perception.sensor_to_arm_rotation, dtype=np.float64
        )
        self._t_sensor_in_arm = np.asarray(
            config.perception.sensor_to_arm_translation, dtype=np.float64
        )

    @property
    def object_position(self) -> FloatArray:
        """Return a copy of the ground-truth object position (for metrics/tests only)."""
        out: FloatArray = self._object_position.copy()
        return out

    @property
    def ee_position(self) -> FloatArray:
        """Return a copy of the actual end-effector position."""
        out: FloatArray = self._ee_position.copy()
        return out

    @property
    def joint_angles(self) -> FloatArray:
        """Return a copy of the current joint angles."""
        out: FloatArray = self._joint_angles.copy()
        return out

    def reset_episode(self, object_position: FloatArray | None = None) -> None:
        """Reset arm to home and place the object at a new random (or given) position."""
        if object_position is None:
            ws_min = np.asarray(self.config.sim.workspace_min, dtype=np.float64)
            ws_max = np.asarray(self.config.sim.workspace_max, dtype=np.float64)
            self._object_position = self._rng.uniform(ws_min, ws_max)
        else:
            pos = np.asarray(object_position, dtype=np.float64)
            if pos.shape != (3,) or not np.all(np.isfinite(pos)):
                raise ValueError("object_position must be a finite 3-vector")
            self._object_position = pos.copy()

        self._ee_position = self._home_position.copy()
        self._joint_angles = self._kinematics.inverse_kinematics(self._ee_position)

    def reset_arm_to_home(self) -> None:
        """Move the arm back to the configured home position without moving the object."""
        self._ee_position = self._home_position.copy()
        self._joint_angles = self._kinematics.inverse_kinematics(self._ee_position)

    def systematic_error_at(self, target_xyz: FloatArray) -> FloatArray:
        """Compute the injected deterministic systematic error at `target_xyz`."""
        return self._cal_offset + self.config.sim.scale_error * (target_xyz - self._scale_ref)

    def step_move(self, target_xyz: FloatArray) -> FloatArray:
        """Move the simulated arm with systematic error and actuator noise."""
        target = np.asarray(target_xyz, dtype=np.float64)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("target_xyz must be a finite 3-vector")

        noise = self._rng.normal(0.0, self.config.sim.actuator_noise_std, size=3)
        actual_xyz = target + self.systematic_error_at(target) + noise
        self._ee_position = actual_xyz.copy()
        self._joint_angles = self._kinematics.inverse_kinematics(self._ee_position)
        self._sim_time += 0.1
        out: FloatArray = actual_xyz.copy()
        return out

    def step_grip(self) -> GripResult:
        """Evaluate grasp success based on actual gripper-to-object distance."""
        self._sim_time += 0.05
        dist = float(np.linalg.norm(self._ee_position - self._object_position))
        if dist < self.config.sim.grasp_tolerance:
            return GripResult(
                success=True,
                gripper_width=self.config.sim.gripper_object_width,
                force=self.config.sim.gripper_success_force,
                message=f"Grasp succeeded (distance={dist:.4f} m)",
            )
        return GripResult(
            success=False,
            gripper_width=0.0,
            force=0.0,
            message=f"Grasp missed (distance={dist:.4f} m)",
        )

    def step_lidar(self) -> LidarReading:
        """Sample a noisy hand-mounted LiDAR measurement toward the object."""
        self._sim_time += 0.01
        rel_arm = self._object_position - self._ee_position - self._t_sensor_in_arm
        rel_sensor = self._r_sensor_to_arm.T @ rel_arm
        noise = self._rng.normal(0.0, self.config.sim.lidar_noise_std, size=3)
        noisy_sensor = rel_sensor + noise
        distance = float(np.linalg.norm(noisy_sensor))
        if distance < 1e-12:
            direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            distance = 1e-12
        else:
            direction = noisy_sensor / distance
        return LidarReading(
            timestamp=self._sim_time,
            distance=distance,
            direction=direction,
            points=None,
        )


class NumpyArmSim(ArmInterface):
    """NumPy-backed ArmInterface implementation."""

    def __init__(self, world: NumpySimWorld) -> None:
        self._world = world

    def get_joint_state(self) -> FloatArray:
        return self._world.joint_angles

    def get_end_effector_pose(self) -> Pose:
        return Pose(position=self._world.ee_position)

    def move_to(self, target_xyz: FloatArray) -> FloatArray:
        return self._world.step_move(target_xyz)

    def close_gripper(self) -> GripResult:
        return self._world.step_grip()


class NumpyLidarSim(LidarInterface):
    """NumPy-backed LidarInterface implementation."""

    def __init__(self, world: NumpySimWorld) -> None:
        self._world = world

    def measure(self) -> LidarReading:
        return self._world.step_lidar()
