"""Standalone 3D PyBullet physics demo for The Construct (with real-time motion).

Uses PyBullet in `p.DIRECT` mode for 100% reliable 3D rigid-body physics (avoiding
Docker/VNC MIT-SHM X11 crashes), while rendering the live 3D KUKA arm link poses
and LiDAR ray in a Matplotlib 3D window (in Graphical Tools) and saving an
animated GIF to `outputs/construct_3d_motion.gif`.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import matplotlib
import numpy as np

from robot_learning.config import AppConfig, load_config
from robot_learning.controller import GraspController
from robot_learning.corrector import HybridCorrector
from robot_learning.experience import ExperienceBuffer
from robot_learning.interfaces import ArmInterface, LidarInterface
from robot_learning.planner import SafetyViolationError, UnreachableTargetError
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
    """3D PyBullet physics scene with a KUKA arm, cube, and LiDAR measurement."""

    def __init__(self, config: AppConfig, seed: int = 42) -> None:
        if not HAS_PYBULLET or p is None or pybullet_data is None:
            raise ImportError(
                "pybullet is required for the 3D physics demo. Install with:\n"
                "  python3 -m pip install pybullet"
            )

        self.config = config
        self._rng = np.random.default_rng(seed)
        self._sim_time = 0.0
        self.trajectory_frames: list[dict[str, Any]] = []

        self.client_id: int = int(p.connect(p.DIRECT))
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client_id)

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
            np.asarray(config.sim.home_position, dtype=np.float64),
            inject_error=False,
            record=False,
        )

    def get_link_positions(self) -> FloatArray:
        """Return 3D positions of the base and every KUKA link from PyBullet."""
        assert p is not None
        pts = [[0.0, 0.0, 0.0]]
        for j in range(self.num_joints):
            state = p.getLinkState(self.arm_id, j, physicsClientId=self.client_id)
            pts.append(list(state[0]))
        return np.asarray(pts, dtype=np.float64)

    def reset_object(self) -> FloatArray:
        """Place the target cube at a new random reachable position."""
        assert p is not None
        ws_min = np.asarray(self.config.sim.workspace_min, dtype=np.float64).copy()
        ws_max = np.asarray(self.config.sim.workspace_max, dtype=np.float64).copy()
        # Keep KUKA target above table/floor clearance so joints do not collide with plane.urdf
        ws_min[2] = max(ws_min[2], 0.15)
        ws_max[2] = max(ws_max[2], 0.40)
        self.object_pos = self._rng.uniform(ws_min, ws_max)
        p.resetBasePositionAndOrientation(
            self.cube_id,
            self.object_pos.tolist(),
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client_id,
        )
        self.move_arm_to_pose(
            np.asarray(self.config.sim.home_position, dtype=np.float64),
            inject_error=False,
            record=False,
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

    def move_arm_to_pose(
        self, target_xyz: FloatArray, inject_error: bool = True, record: bool = True
    ) -> FloatArray:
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
            maxNumIterations=200,
            residualThreshold=1e-5,
            physicsClientId=self.client_id,
        )
        for j in range(self.num_joints):
            p.setJointMotorControl2(
                bodyIndex=self.arm_id,
                jointIndex=j,
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(joint_poses[j]),
                force=500.0,
                positionGain=0.35,
                velocityGain=1.0,
                physicsClientId=self.client_id,
            )

        for step_idx in range(150):
            p.stepSimulation(physicsClientId=self.client_id)
            self._sim_time += 1.0 / 120.0
            if record and step_idx % 15 == 0 and len(self.trajectory_frames) < 250:
                self.trajectory_frames.append(
                    {
                        "links": self.get_link_positions(),
                        "obj": self.object_pos.copy(),
                        "status": "Moving...",
                    }
                )
            if (
                step_idx >= 30
                and float(np.linalg.norm(self.get_ee_position() - physical_target)) < 5e-4
            ):
                break

        if record and len(self.trajectory_frames) < 250:
            self.trajectory_frames.append(
                {
                    "links": self.get_link_positions(),
                    "obj": self.object_pos.copy(),
                    "status": "Reached target",
                }
            )
        return self.get_ee_position()

    def close_gripper(self) -> GripResult:
        ee = self.get_ee_position()
        dist = float(np.linalg.norm(ee - self.object_pos))
        tol = max(self.config.sim.grasp_tolerance, 0.015)
        success = dist < tol
        if self.trajectory_frames:
            self.trajectory_frames[-1]["status"] = (
                f"GRASP SUCCEEDED ({dist * 1000:.1f} mm)"
                if success
                else f"MISSED ({dist * 1000:.1f} mm) -> Learning"
            )
            self.trajectory_frames[-1]["success"] = success
        if success:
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
        ee = self.get_ee_position()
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
        return self._scene.move_arm_to_pose(target_xyz, inject_error=True, record=True)

    def close_gripper(self) -> GripResult:
        return self._scene.close_gripper()


class ConstructLidarAdapter(LidarInterface):
    """LidarInterface implementation backed by the 3D PyBullet scene."""

    def __init__(self, scene: ConstructPyBulletScene) -> None:
        self._scene = scene

    def measure(self) -> LidarReading:
        return self._scene.measure_lidar()


def _render_frames(frames: list[dict[str, Any]], output_gif: Path, show_live: bool) -> None:
    if not frames:
        return
    if not show_live:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    output_gif.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7, 6), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection="3d")

    def _draw(idx: int) -> list[Any]:
        ax.cla()
        fr = frames[idx]
        links: FloatArray = fr["links"]
        obj: FloatArray = fr["obj"]
        ee = links[-1]

        ax.plot(
            links[:, 0],
            links[:, 1],
            links[:, 2],
            color="black",
            linewidth=3.5,
            marker="o",
            markersize=5,
            label="KUKA 3D Arm",
        )
        ax.scatter([obj[0]], [obj[1]], [obj[2]], color="tab:blue", s=90, label="Target Cube")
        ax.plot(
            [ee[0], obj[0]],
            [ee[1], obj[1]],
            [ee[2], obj[2]],
            color="tab:orange",
            linestyle=":",
            linewidth=1.8,
            label="LiDAR Ray",
        )
        if fr.get("success") is True:
            ax.scatter([ee[0]], [ee[1]], [ee[2]], color="tab:green", s=120, marker="o")
        elif fr.get("success") is False:
            ax.scatter([ee[0]], [ee[1]], [ee[2]], color="tab:red", s=120, marker="x")

        ax.set_xlim(-0.1, 0.7)
        ax.set_ylim(-0.4, 0.4)
        ax.set_zlim(0.0, 0.9)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title(f"PyBullet 3D Physics | {fr['status']}")
        ax.legend(loc="upper left", fontsize=8)
        return []

    anim = FuncAnimation(fig, _draw, frames=len(frames), interval=140, blit=False)
    anim.save(output_gif, writer=PillowWriter(fps=7))
    print(f"Saved 3D PyBullet motion GIF to {output_gif}")

    if show_live:
        with contextlib.suppress(Exception):
            plt.show()
    plt.close(fig)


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
        help="Do not open live Matplotlib window (still saves GIF)",
    )
    parser.add_argument(
        "--output-gif",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "construct_3d_motion.gif",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    show_live = (not args.headless) and bool(os.environ.get("DISPLAY"))
    print(f"Starting 3D PyBullet Physics Demo (episodes={args.episodes}, live_window={show_live})")

    scene = ConstructPyBulletScene(cfg, seed=cfg.seed)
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
            try:
                outcome = controller.run_episode()
            except (SafetyViolationError, UnreachableTargetError) as exc:
                print(f"Episode {ep}/{args.episodes} | safety stop: {exc}")
                continue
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
        frames = list(scene.trajectory_frames)
    finally:
        scene.close()

    _render_frames(frames, output_gif=args.output_gif, show_live=show_live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
