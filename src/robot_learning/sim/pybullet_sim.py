"""Optional headless PyBullet simulator (uses p.DIRECT only, never opens a GUI)."""

from __future__ import annotations

import numpy as np

from robot_learning.config import AppConfig
from robot_learning.interfaces import ArmInterface, LidarInterface
from robot_learning.planner import ArmKinematics
from robot_learning.types import FloatArray, GripResult, LidarReading, Pose

try:
    import pybullet as _p

    HAS_PYBULLET = True
except ImportError:
    _p = None
    HAS_PYBULLET = False


class PyBulletSimWorld:
    """Headless PyBullet simulation world using p.DIRECT physics client."""

    def __init__(self, config: AppConfig, seed: int | None = None) -> None:
        if not HAS_PYBULLET or _p is None:
            raise ImportError(
                "pybullet is not installed. Install optional extra with: "
                "pip install -e '.[pybullet]'"
            )
        self.config = config
        effective_seed = config.seed if seed is None else seed
        self._rng = np.random.default_rng(effective_seed)
        self._kinematics = ArmKinematics(config.arm, config.safety)
        self._client_id: int = int(_p.connect(_p.DIRECT))
        _p.setGravity(0.0, 0.0, -9.81, physicsClientId=self._client_id)

        ws_min = np.asarray(config.sim.workspace_min, dtype=np.float64)
        ws_max = np.asarray(config.sim.workspace_max, dtype=np.float64)
        self._object_position: FloatArray = self._rng.uniform(ws_min, ws_max)
        self._ee_position: FloatArray = np.asarray(config.sim.home_position, dtype=np.float64)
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

        # Create a lightweight sphere body for the target object in PyBullet.
        col_shape = _p.createCollisionShape(
            _p.GEOM_SPHERE, radius=0.02, physicsClientId=self._client_id
        )
        self._object_body = int(
            _p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col_shape,
                basePosition=self._object_position.tolist(),
                physicsClientId=self._client_id,
            )
        )

    def close(self) -> None:
        """Disconnect the headless PyBullet physics client."""
        if HAS_PYBULLET and _p is not None and self._client_id >= 0:
            _p.disconnect(physicsClientId=self._client_id)
            self._client_id = -1

    @property
    def object_position(self) -> FloatArray:
        out: FloatArray = self._object_position.copy()
        return out

    @property
    def ee_position(self) -> FloatArray:
        out: FloatArray = self._ee_position.copy()
        return out

    @property
    def joint_angles(self) -> FloatArray:
        out: FloatArray = self._joint_angles.copy()
        return out

    def step_move(self, target_xyz: FloatArray) -> FloatArray:
        assert _p is not None
        target = np.asarray(target_xyz, dtype=np.float64)
        noise = self._rng.normal(0.0, self.config.sim.actuator_noise_std, size=3)
        systematic = self._cal_offset + self.config.sim.scale_error * (target - self._scale_ref)
        actual_xyz = target + systematic + noise
        self._ee_position = actual_xyz.copy()
        self._joint_angles = self._kinematics.inverse_kinematics(self._ee_position)
        _p.stepSimulation(physicsClientId=self._client_id)
        self._sim_time += 0.1
        out: FloatArray = actual_xyz.copy()
        return out

    def step_grip(self) -> GripResult:
        self._sim_time += 0.05
        dist = float(np.linalg.norm(self._ee_position - self._object_position))
        if dist < self.config.sim.grasp_tolerance:
            return GripResult(
                success=True,
                gripper_width=self.config.sim.gripper_object_width,
                force=self.config.sim.gripper_success_force,
                message=f"PyBullet grasp succeeded (distance={dist:.4f} m)",
            )
        return GripResult(
            success=False,
            gripper_width=0.0,
            force=0.0,
            message=f"PyBullet grasp missed (distance={dist:.4f} m)",
        )

    def step_lidar(self) -> LidarReading:
        assert _p is not None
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


class PyBulletArmSim(ArmInterface):
    """Headless PyBullet ArmInterface implementation."""

    def __init__(self, world: PyBulletSimWorld) -> None:
        self._world = world

    def get_joint_state(self) -> FloatArray:
        return self._world.joint_angles

    def get_end_effector_pose(self) -> Pose:
        return Pose(position=self._world.ee_position)

    def move_to(self, target_xyz: FloatArray) -> FloatArray:
        return self._world.step_move(target_xyz)

    def close_gripper(self) -> GripResult:
        return self._world.step_grip()


class PyBulletLidarSim(LidarInterface):
    """Headless PyBullet LidarInterface implementation."""

    def __init__(self, world: PyBulletSimWorld) -> None:
        self._world = world

    def measure(self) -> LidarReading:
        return self._world.step_lidar()
