"""Visual representations of the robotic arm grasp-learning system."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from robot_learning.config import AppConfig
from robot_learning.controller import GraspController
from robot_learning.corrector import HybridCorrector
from robot_learning.dataset import DatasetSimulationResult, RealisticSimWorld
from robot_learning.experience import ExperienceBuffer
from robot_learning.metrics import EpisodeRecord
from robot_learning.planner import ArmKinematics
from robot_learning.sim.numpy_sim import NumpyArmSim, NumpyLidarSim
from robot_learning.types import FloatArray


def _arm_link_points(
    kin: ArmKinematics, joints: FloatArray
) -> tuple[list[float], list[float], list[float]]:
    """Compute 3D coordinates of [base, shoulder, elbow, end_effector]."""
    q0, q1 = float(joints[0]), float(joints[1])
    base = np.array([0.0, 0.0, 0.0])
    shoulder = np.array([0.0, 0.0, kin.shoulder_z])
    r_elbow = kin.l2 * math.cos(q1)
    elbow = np.array(
        [
            r_elbow * math.cos(q0),
            r_elbow * math.sin(q0),
            kin.shoulder_z + kin.l2 * math.sin(q1),
        ]
    )
    ee = kin.forward_kinematics(joints)
    pts = np.vstack([base, shoulder, elbow, ee])
    return pts[:, 0].tolist(), pts[:, 1].tolist(), pts[:, 2].tolist()


def _rolling_mean(values: list[float], window: int = 50) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / float(window)
    valid: FloatArray = np.convolve(arr, kernel, mode="valid")
    return valid


def _attempt_errors_mm(records: list[EpisodeRecord], attempt_idx: int) -> list[float]:
    errs: list[float] = []
    for rec in records:
        if len(rec.attempts) >= attempt_idx and rec.ground_truth_object is not None:
            pos = rec.attempts[attempt_idx - 1].actual_end_position
            errs.append(float(np.linalg.norm(pos - rec.ground_truth_object)) * 1000.0)
    return errs


def render_system_visualization(
    config: AppConfig,
    result: DatasetSimulationResult,
    output_path: str | Path | None = None,
) -> Path:
    """Render a 4-panel dashboard visualizing 3D arm grasps, error fields, and learning."""
    out = Path(config.dataset.visualization_png if output_path is None else output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    kin = ArmKinematics(config.arm, config.safety)
    fig = plt.figure(figsize=(14, 10), dpi=130)

    # Panel 1: 3D Arm & Sample Grasp Episodes
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    sample_records = result.hybrid_records[-20:]
    for rec in sample_records:
        if rec.ground_truth_object is None or len(rec.attempts) < 2:
            continue
        obj = rec.ground_truth_object
        att1 = rec.attempts[0].actual_end_position
        att2 = rec.attempts[1].actual_end_position
        ax1.scatter([obj[0]], [obj[1]], [obj[2]], color="tab:blue", s=22, alpha=0.7)
        ax1.scatter([att1[0]], [att1[1]], [att1[2]], color="tab:red", marker="x", s=28, alpha=0.8)
        ax1.scatter(
            [att2[0]], [att2[1]], [att2[2]], color="tab:green", marker="o", s=22, alpha=0.8
        )

    last_rec = sample_records[-1]
    last_joints = kin.inverse_kinematics(last_rec.attempts[-1].actual_end_position)
    lx, ly, lz = _arm_link_points(kin, last_joints)
    ax1.plot(lx, ly, lz, color="black", linewidth=3.5, marker="o", markersize=6, label="3-DOF Arm")
    ax1.scatter([], [], [], color="tab:blue", label="Object (True)")
    ax1.scatter([], [], [], color="tab:red", marker="x", label="Attempt 1 (Miss)")
    ax1.scatter([], [], [], color="tab:green", label="Attempt 2 (Grasp)")
    ax1.set_title("3D Arm Pose & Recent Grasp Attempts")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8)

    # Panel 2: Rolling Attempt 2 Error Across Dataset
    ax2 = fig.add_subplot(2, 2, 2)
    bias_e2 = _attempt_errors_mm(result.bias_records, 2)
    hyb_e2 = _attempt_errors_mm(result.hybrid_records, 2)
    window = max(10, min(50, len(hyb_e2) // 10))
    b_roll = _rolling_mean(bias_e2, window=window)
    h_roll = _rolling_mean(hyb_e2, window=window)
    ax2.plot(np.arange(len(b_roll)) + window, b_roll, label="Bias-Only (Attempt 2)", lw=2)
    ax2.plot(np.arange(len(h_roll)) + window, h_roll, label="Hybrid Bias+GP (Attempt 2)", lw=2)
    ax2.axhline(
        config.sim.grasp_tolerance * 1000.0,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label=f"Grasp Tolerance ({config.sim.grasp_tolerance * 1000:.0f} mm)",
    )
    ax2.set_title(f"Online Adaptation Over {result.num_episodes} Dataset Episodes")
    ax2.set_xlabel("Episode Index")
    ax2.set_ylabel(f"Rolling Mean Error (mm, window={window})")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    # Panel 3: Spatial Error Map (XY Plane) After Learning
    ax3 = fig.add_subplot(2, 2, 3)
    tail = result.hybrid_records[-min(400, len(result.hybrid_records)) :]
    xs, ys, err_mm = [], [], []
    for rec in tail:
        if rec.ground_truth_object is not None and len(rec.attempts) >= 2:
            xs.append(float(rec.ground_truth_object[0]))
            ys.append(float(rec.ground_truth_object[1]))
            err_mm.append(
                float(
                    np.linalg.norm(
                        rec.attempts[1].actual_end_position - rec.ground_truth_object
                    )
                )
                * 1000.0
            )
    sc = ax3.scatter(xs, ys, c=err_mm, cmap="viridis", s=18, vmin=0.0, vmax=15.0)
    fig.colorbar(sc, ax=ax3, label="Attempt 2 Residual Error (mm)")
    ax3.set_title("Spatial Residual Error Across Workspace (Hybrid)")
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.grid(True, alpha=0.3)

    # Panel 4: Error Distribution Histogram
    ax4 = fig.add_subplot(2, 2, 4)
    e1 = _attempt_errors_mm(result.hybrid_records, 1)
    ax4.hist(e1, bins=30, alpha=0.6, color="tab:red", label="Attempt 1 (Uncorrected)")
    ax4.hist(hyb_e2, bins=30, alpha=0.7, color="tab:green", label="Attempt 2 (Hybrid)")
    ax4.axvline(
        config.sim.grasp_tolerance * 1000.0,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Grasp Tolerance",
    )
    ax4.set_title("Grasp Error Distribution (Before vs. After Correction)")
    ax4.set_xlabel("Position Error (mm)")
    ax4.set_ylabel("Episode Count")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle(
        f"Robotic Arm Grasp-Learning System — {result.num_episodes} Realistic Trials\n"
        f"Second-Try Success: Bias={result.bias_metrics.second_try_success_rate * 100:.1f}% | "
        f"Hybrid={result.hybrid_metrics.second_try_success_rate * 100:.1f}%",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def render_grasp_animation(
    config: AppConfig,
    output_path: str | Path | None = None,
    num_episodes: int | None = None,
) -> Path:
    """Render an animated 3D GIF showing the robotic arm missing and recovering."""
    out = Path(config.dataset.animation_gif if output_path is None else output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_eps = config.dataset.animation_episodes if num_episodes is None else num_episodes

    kin = ArmKinematics(config.arm, config.safety)
    corrector = HybridCorrector(
        config.corrector, max_buffer_size=config.experience.max_size, seed=config.seed
    )
    exp = ExperienceBuffer(config.experience.max_size)

    frames: list[dict[str, Any]] = []
    home = np.asarray(config.sim.home_position, dtype=np.float64)

    for ep in range(n_eps):
        world = RealisticSimWorld(config, seed=config.seed + ep)
        ctrl = GraspController(
            config=config,
            arm=NumpyArmSim(world),
            lidar=NumpyLidarSim(world),
            corrector=corrector,
            experience=exp,
        )
        outcome = ctrl.run_episode()
        obj = world.object_position

        prev_pos = home.copy()
        for att in outcome.attempts:
            # Interpolate arm motion smoothly in 6 frames per attempt.
            for alpha in np.linspace(0.0, 1.0, 6):
                pos = (1.0 - alpha) * prev_pos + alpha * att.actual_end_position
                frames.append(
                    {
                        "ep": ep + 1,
                        "attempt": att.attempt_index,
                        "ee": pos,
                        "obj": obj,
                        "success": att.success if alpha == 1.0 else None,
                        "err_mm": float(np.linalg.norm(pos - obj)) * 1000.0,
                    }
                )
            # Pause briefly at the end of the attempt to show outcome.
            for _ in range(3):
                frames.append(frames[-1])
            prev_pos = att.actual_end_position.copy()

    fig = plt.figure(figsize=(7, 6), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection="3d")

    def _update(frame_idx: int) -> list[Any]:
        ax.cla()
        fr = frames[frame_idx]
        ee: FloatArray = fr["ee"]
        obj: FloatArray = fr["obj"]
        joints = kin.inverse_kinematics(ee)
        lx, ly, lz = _arm_link_points(kin, joints)

        ax.plot(lx, ly, lz, color="black", linewidth=4.0, marker="o", markersize=6, label="Arm")
        ax.scatter([obj[0]], [obj[1]], [obj[2]], color="tab:blue", s=90, label="Target Object")
        ax.plot(
            [ee[0], obj[0]],
            [ee[1], obj[1]],
            [ee[2], obj[2]],
            color="tab:orange",
            linestyle=":",
            linewidth=1.5,
            label="LiDAR Ray",
        )

        status = "Moving..."
        if fr["success"] is True:
            status = "GRASP SUCCEEDED"
            ax.scatter([ee[0]], [ee[1]], [ee[2]], color="tab:green", s=110, marker="o")
        elif fr["success"] is False:
            status = "MISSED -> Learning Error"
            ax.scatter([ee[0]], [ee[1]], [ee[2]], color="tab:red", s=110, marker="x")

        ax.set_xlim(0.0, 0.65)
        ax.set_ylim(-0.35, 0.35)
        ax.set_zlim(0.0, 0.50)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title(
            f"Episode {fr['ep']} | Attempt {fr['attempt']} | {status}\n"
            f"Gripper-to-Object Error: {fr['err_mm']:.1f} mm"
        )
        ax.legend(loc="upper left", fontsize=8)
        return []

    anim = FuncAnimation(fig, _update, frames=len(frames), interval=140, blit=False)
    anim.save(out, writer=PillowWriter(fps=7))
    plt.close(fig)
    return out
