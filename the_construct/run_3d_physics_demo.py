"""Standalone 3D PyBullet physics demo for The Construct (with real-time motion).

Run in The Construct terminal:
    python3 the_construct/run_3d_physics_demo.py --episodes 5

Then open the 'Graphical Tools' window in The Construct to watch the 3D KUKA arm
attempt to grasp the object, miss on Attempt 1, measure the error with its
hand-mounted LiDAR ray, learn online, and succeed on Attempt 2+.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from robot_learning.config import AppConfig, load_config
from robot_learning.controller import GraspController
from robot_learning.corrector import HybridCorrector
from robot_learning.experience import ExperienceBuffer
from robot_learning.interfaces import ArmInterface, LidarInterface
from robot_learning.types import FloatArray, GripResult, LidarReading, Pose

try:
    import pybullet as p
    import pybullet_data  # type: ignore[import-not-found]

    HAS_PYBULLET = True
except ImportError:
    p = None
    pybullet_data = None
    HAS_PYBULLET = False


class ConstructPyBulletScene:
    """3D PyBullet physics scene with a KUKA arm, table, cube, and LiDAR ray."""

    def __init__(self, config: AppConfig, use_gui: bool = True, seed: int = 42) -> None:
        if not HAS_PYBULLET or p is None or pybullet_data is None:
            raise ImportError(
                "pybullet is required for the 3D physics demo. Install with:\n"
                "  pip install pybullet"
            )

        self.config = config
        self.use_gui = use_gui
        self._rng = np.random.default_rng(seed)
        self._sim_time = 0.0
        self._debug_line_id: int | None = None

        mode = p.GUI if use_gui else p.DIRECT
        self.client_id: int = int(p.connect(mode))
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client_id)

        if use_gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.35,
                cameraYaw=45.0,
                cameraPitch=-28.0,
                cameraTargetPosition=[0.35, 0.0, 0.20],
                physicsClientId=self.client_id,
            )

        p.loadURDF("plane.urdf", physicsClientId=self.client_id)
        self.arm_id: int = int(
            p.loadURDF(
                "kuka_iiwa/model.urdf",
                basePosition=[0.0, 0.0, 0.0],
                useFixedBase=True,
                physicsClientId=self.client_id,
            )
        )
        self.num_joints: int = int(p.getNumJoints(self.arm_id, physicsClientId=self.client_id))
        self.ee_link_idx: int = self.num_joints - 1

        # Target object (small cube)
        self.object_pos = np.array([0.45, 0.05, 0.25], dtype=np.float64)
        self.cube_id: int = int(
            p.loadURDF(
                "cube_small.urdf",
                basePosition=self.object_pos.tolist(),
                useFixedBase=True,
                physicsClientId=self.client_id,
            )
        )

        self._cal_offset = np.asarray(config.sim.calibration_offset, dtype=np.float64)
        self._scale_ref = np.asarray(config.sim.scale_reference, dtype=np.float64)
        self.move_arm_to_pose(
            np.asarray(self.config.sim.home_position, dtype=np.float64), inject_error=False
        )

    def reset_object(self) -> FloatArray:
        """Place the target cube at a new random reachable position."""
        assert p is not None
        ws_min = np.asarray(self.config.sim.workspace_min, dtype=np.float64)
        ws_max = np.asarray(self.config.sim.workspace_max, dtype=np.float64)
        self.object_pos = self._rng.uniform(ws_min, ws_max)
        p.resetBasePositionAndOrientation(
            self.cube_id,
            self.object_pos.tolist(),
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client_id,
        )
        self.move_arm_to_pose(
            np.asarray(self.config.sim.home_position, dtype=np.float64), inject_error=False
        )
        out: FloatArray = self.object_pos.copy()
        return out

    def get_ee_position(self) -> FloatArray:
        assert p is not None
        state = p.getLinkState(self.arm_id, self.ee_link_idx, physicsClientId=self.client_id)
        return np.asarray(state[0], dtype=np.float64)

    def get_joint_angles(self) -> FloatArray:
        assert p is not None
        states = p.getJointStates(
            self.arm_id, list(range(self.num_joints)), physicsClientId=self.client_id
        )
        return np.asarray([s[0] for s in states], dtype=np.float64)

    def move_arm_to_pose(self, target_xyz: FloatArray, inject_error: bool = True) -> FloatArray:
        """Move the 3D KUKA arm in PyBullet physics toward `target_xyz`."""
        assert p is not None
        target = np.asarray(target_xyz, dtype=np.float64)
        if inject_error:
            noise = self._rng.normal(0.0, self.config.sim.actuator_noise_std, size=3)
            systematic = self._cal_offset + self.config.sim.scale_error * (
                target - self._scale_ref
            )
            physical_target = target + systematic + noise
        else:
            physical_target = target

        joint_poses = p.calculateInverseKinematics(
            self.arm_id,
            self.ee_link_idx,
            physical_target.tolist(),
            physicsClientId=self.client_id,
        )
        for j in range(self.num_joints):
            p.setJointMotorControl2(
                bodyIndex=self.arm_id,
                jointIndex=j,
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(joint_poses[j]),
                force=200.0,
                physicsClientId=self.client_id,
            )

        steps = 80 if self.use_gui else 40
        for _ in range(steps):
            p.stepSimulation(physicsClientId=self.client_id)
            if self.use_gui:
                time.sleep(1.0 / 120.0)
            self._sim_time += 1.0 / 120.0

        return self.get_ee_position()

    def close_gripper(self) -> GripResult:
        ee = self.get_ee_position()
        dist = float(np.linalg.norm(ee - self.object_pos))
        # Allow slightly larger visual tolerance for KUKA link center vs cube center
        tol = max(self.config.sim.grasp_tolerance, 0.015)
        if dist < tol:
            return GripResult(
                success=True,
                gripper_width=self.config.sim.gripper_object_width,
                force=self.config.sim.gripper_success_force,
                message=f"3D Grasp succeeded (dist={dist * 1000:.1f} mm)",
            )
        return GripResult(
            success=False,
            gripper_width=0.0,
            force=0.0,
            message=f"3D Grasp missed (dist={dist * 1000:.1f} mm)",
        )

    def measure_lidar(self) -> LidarReading:
        assert p is not None
        ee = self.get_ee_position()
        if self.use_gui:
            if self._debug_line_id is not None:
                p.removeUserDebugItem(self._debug_line_id, physicsClientId=self.client_id)
            self._debug_line_id = int(
                p.addUserDebugLine(
                    ee.tolist(),
                    self.object_pos.tolist(),
                    lineColorRGB=[1.0, 0.4, 0.0],
                    lineWidth=2.5,
                    physicsClientId=self.client_id,
                )
            )
        rel = self.object_pos - ee
        noisy = rel + self._rng.normal(0.0, self.config.sim.lidar_noise_std, size=3)
        dist = max(float(np.linalg.norm(noisy)), 1e-12)
        self._sim_time += 0.01
        return LidarReading(
            timestamp=self._sim_time,
            distance=dist,
            direction=noisy / dist,
            points=None,
        )

    def close(self) -> None:
        if HAS_PYBULLET and p is not None:
            p.disconnect(physicsClientId=self.client_id)


class ConstructArmAdapter(ArmInterface):
    """ArmInterface implementation backed by the 3D PyBullet KUKA scene."""

    def __init__(self, scene: ConstructPyBulletScene) -> None:
        self._scene = scene

    def get_joint_state(self) -> FloatArray:
        return self._scene.get_joint_angles()

    def get_end_effector_pose(self) -> Pose:
        return Pose(position=self._scene.get_ee_position())

    def move_to(self, target_xyz: FloatArray) -> FloatArray:
        return self._scene.move_arm_to_pose(target_xyz, inject_error=True)

    def close_gripper(self) -> GripResult:
        return self._scene.close_gripper()


class ConstructLidarAdapter(LidarInterface):
    """LidarInterface implementation backed by the 3D PyBullet scene."""

    def __init__(self, scene: ConstructPyBulletScene) -> None:
        self._scene = scene

    def measure(self) -> LidarReading:
        return self._scene.measure_lidar()


def main() -> int:
    parser = argparse.ArgumentParser(description="3D PyBullet Physics Demo for The Construct")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config.yaml",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of 3D episodes to run")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI (auto-selected if DISPLAY is unset)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    use_gui = (not args.headless) and bool(os.environ.get("DISPLAY"))
    print(f"Starting 3D PyBullet Physics Demo (GUI={use_gui}, episodes={args.episodes})")

    scene = ConstructPyBulletScene(cfg, use_gui=use_gui, seed=cfg.seed)
    arm = ConstructArmAdapter(scene)
    lidar = ConstructLidarAdapter(scene)
    corrector = HybridCorrector(
        cfg.corrector, max_buffer_size=cfg.experience.max_size, seed=cfg.seed
    )
    exp = ExperienceBuffer(cfg.experience.max_size)
    controller = GraspController(
        config=cfg, arm=arm, lidar=lidar, corrector=corrector, experience=exp
    )

    try:
        for ep in range(1, args.episodes + 1):
            obj = scene.reset_object()
            outcome = controller.run_episode()
            print(
                f"Episode {ep}/{args.episodes} | object={obj.round(3).tolist()} | "
                f"success={outcome.success} | attempts={len(outcome.attempts)}"
            )
            for att in outcome.attempts:
                err_mm = float(np.linalg.norm(att.actual_end_position - obj)) * 1000.0
                print(
                    f"  Attempt {att.attempt_index}: success={att.success} | "
                    f"error={err_mm:.1f} mm"
                )
    finally:
        scene.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
