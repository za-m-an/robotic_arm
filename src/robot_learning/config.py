"""Configuration dataclasses, YAML loader, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _as_vec3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element list/tuple, got {value!r}")
    out = (float(value[0]), float(value[1]), float(value[2]))
    if not all(np.isfinite(out)):
        raise ValueError(f"{name} must contain finite floats, got {value!r}")
    return out


def _as_mat3(value: Any, name: str) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a 3x3 matrix, got {value!r}")
    rows = tuple(_as_vec3(row, f"{name}[]") for row in value)
    return rows


@dataclass(frozen=True)
class SimConfig:
    """Simulator parameters and injected systematic/random error settings."""

    backend: str = "numpy"
    home_position: tuple[float, float, float] = (0.15, 0.0, 0.30)
    workspace_min: tuple[float, float, float] = (0.25, -0.25, 0.05)
    workspace_max: tuple[float, float, float] = (0.55, 0.25, 0.35)
    calibration_offset: tuple[float, float, float] = (0.025, -0.015, 0.010)
    scale_error: float = 0.02
    scale_reference: tuple[float, float, float] = (0.40, 0.0, 0.20)
    lidar_noise_std: float = 0.003
    actuator_noise_std: float = 0.001
    grasp_tolerance: float = 0.010
    gripper_open_width: float = 0.08
    gripper_object_width: float = 0.04
    gripper_success_force: float = 15.0

    def validate(self) -> None:
        if self.backend not in {"numpy", "pybullet"}:
            raise ValueError(f"sim.backend must be 'numpy' or 'pybullet', got {self.backend!r}")
        for lo, hi in zip(self.workspace_min, self.workspace_max, strict=True):
            if lo >= hi:
                raise ValueError("sim.workspace_min must be strictly less than sim.workspace_max")
        if self.lidar_noise_std < 0.0:
            raise ValueError("sim.lidar_noise_std must be >= 0")
        if self.actuator_noise_std < 0.0:
            raise ValueError("sim.actuator_noise_std must be >= 0")
        if self.grasp_tolerance <= 0.0:
            raise ValueError("sim.grasp_tolerance must be > 0")
        if self.gripper_open_width <= 0.0 or self.gripper_object_width <= 0.0:
            raise ValueError("gripper widths must be > 0")
        if self.gripper_success_force <= 0.0:
            raise ValueError("sim.gripper_success_force must be > 0")


@dataclass(frozen=True)
class PerceptionConfig:
    """LiDAR perception and sensor-to-arm calibration parameters."""

    num_readings: int = 5
    sensor_to_arm_rotation: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    sensor_to_arm_translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_lidar_range: float = 2.0

    def validate(self) -> None:
        if self.num_readings < 1:
            raise ValueError("perception.num_readings must be >= 1")
        if self.max_lidar_range <= 0.0:
            raise ValueError("perception.max_lidar_range must be > 0")
        rot = np.asarray(self.sensor_to_arm_rotation, dtype=np.float64)
        if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
            raise ValueError("perception.sensor_to_arm_rotation must be a finite 3x3 matrix")


@dataclass(frozen=True)
class ArmConfig:
    """Kinematic parameters and IK solver settings."""

    link1_length: float = 0.20
    link2_length: float = 0.35
    link3_length: float = 0.35
    base_height: float = 0.10
    ik_damping: float = 0.01
    ik_max_iters: int = 200
    ik_tolerance: float = 1.0e-7

    def validate(self) -> None:
        if self.link1_length <= 0.0 or self.link2_length <= 0.0 or self.link3_length <= 0.0:
            raise ValueError("arm link lengths must be > 0")
        if self.base_height < 0.0:
            raise ValueError("arm.base_height must be >= 0")
        if self.ik_damping <= 0.0:
            raise ValueError("arm.ik_damping must be > 0")
        if self.ik_max_iters < 1:
            raise ValueError("arm.ik_max_iters must be >= 1")
        if self.ik_tolerance <= 0.0:
            raise ValueError("arm.ik_tolerance must be > 0")


@dataclass(frozen=True)
class SafetyConfig:
    """Safety limits enforced before commanding arm motion."""

    workspace_min: tuple[float, float, float] = (0.05, -0.45, 0.02)
    workspace_max: tuple[float, float, float] = (0.70, 0.45, 0.55)
    max_step_size: float = 0.80
    max_correction_m: float = 0.10

    def validate(self) -> None:
        for lo, hi in zip(self.workspace_min, self.workspace_max, strict=True):
            if lo >= hi:
                raise ValueError(
                    "safety.workspace_min must be strictly less than safety.workspace_max"
                )
        if self.max_step_size <= 0.0:
            raise ValueError("safety.max_step_size must be > 0")
        if self.max_correction_m < 0.0:
            raise ValueError("safety.max_correction_m must be >= 0")


@dataclass(frozen=True)
class ExperienceConfig:
    """Experience buffer capacity configuration."""

    max_size: int = 200

    def validate(self) -> None:
        if self.max_size < 1:
            raise ValueError("experience.max_size must be >= 1")


@dataclass(frozen=True)
class CorrectorConfig:
    """Online error corrector hyperparameters."""

    type: str = "hybrid"
    bias_process_noise: float = 1.0e-6
    bias_measurement_noise: float = 9.0e-6
    bias_initial_variance: float = 1.0e-2
    gp_length_scale: float = 0.15
    gp_noise_level: float = 1.0e-5
    gp_min_samples: int = 5
    gp_uncertainty_shrink_scale: float = 0.05

    def validate(self) -> None:
        if self.type not in {"bias", "gp", "hybrid"}:
            raise ValueError(f"corrector.type must be 'bias', 'gp', or 'hybrid', got {self.type!r}")
        if self.bias_process_noise < 0.0:
            raise ValueError("corrector.bias_process_noise must be >= 0")
        if self.bias_measurement_noise <= 0.0:
            raise ValueError("corrector.bias_measurement_noise must be > 0")
        if self.bias_initial_variance <= 0.0:
            raise ValueError("corrector.bias_initial_variance must be > 0")
        if self.gp_length_scale <= 0.0:
            raise ValueError("corrector.gp_length_scale must be > 0")
        if self.gp_noise_level <= 0.0:
            raise ValueError("corrector.gp_noise_level must be > 0")
        if self.gp_min_samples < 1:
            raise ValueError("corrector.gp_min_samples must be >= 1")
        if self.gp_uncertainty_shrink_scale <= 0.0:
            raise ValueError("corrector.gp_uncertainty_shrink_scale must be > 0")


@dataclass(frozen=True)
class ControllerConfig:
    """Grasp retry loop settings."""

    max_attempts: int = 5

    def validate(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("controller.max_attempts must be >= 1")


@dataclass(frozen=True)
class BenchmarkConfig:
    """Benchmark runner settings."""

    num_episodes: int = 500
    output_plot_path: str = "outputs/learning_curve.png"

    def validate(self) -> None:
        if self.num_episodes < 1:
            raise ValueError("benchmark.num_episodes must be >= 1")
        if not self.output_plot_path:
            raise ValueError("benchmark.output_plot_path must be non-empty")


@dataclass(frozen=True)
class DatasetConfig:
    """Realistic dataset generation and visualization settings."""

    num_episodes: int = 2000
    dataset_path: str = "data/real_sim_dataset.jsonl"
    nonlinear_sag: float = 0.015
    outlier_prob: float = 0.05
    outlier_scale: float = 0.04
    visualization_png: str = "outputs/system_visualization.png"
    animation_gif: str = "outputs/grasp_animation.gif"
    animation_episodes: int = 4

    def validate(self) -> None:
        if self.num_episodes < 1:
            raise ValueError("dataset.num_episodes must be >= 1")
        if not self.dataset_path:
            raise ValueError("dataset.dataset_path must be non-empty")
        if not (0.0 <= self.outlier_prob <= 1.0):
            raise ValueError("dataset.outlier_prob must be in [0, 1]")
        if self.outlier_scale < 0.0:
            raise ValueError("dataset.outlier_scale must be >= 0")
        if self.animation_episodes < 1:
            raise ValueError("dataset.animation_episodes must be >= 1")


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    seed: int = 42
    sim: SimConfig = field(default_factory=SimConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    experience: ExperienceConfig = field(default_factory=ExperienceConfig)
    corrector: CorrectorConfig = field(default_factory=CorrectorConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        self.sim.validate()
        self.perception.validate()
        self.arm.validate()
        self.safety.validate()
        self.experience.validate()
        self.corrector.validate()
        self.controller.validate()
        self.benchmark.validate()
        self.dataset.validate()


def load_config(path: str | Path) -> AppConfig:
    """Load and validate an AppConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config YAML root must be a mapping")

    sim_raw = raw.get("sim", {})
    perc_raw = raw.get("perception", {})
    arm_raw = raw.get("arm", {})
    safety_raw = raw.get("safety", {})
    exp_raw = raw.get("experience", {})
    corr_raw = raw.get("corrector", {})
    ctrl_raw = raw.get("controller", {})
    bench_raw = raw.get("benchmark", {})
    ds_raw = raw.get("dataset", {})

    sim = SimConfig(
        backend=str(sim_raw.get("backend", "numpy")),
        home_position=_as_vec3(
            sim_raw.get("home_position", [0.15, 0.0, 0.30]), "sim.home_position"
        ),
        workspace_min=_as_vec3(
            sim_raw.get("workspace_min", [0.25, -0.25, 0.05]), "sim.workspace_min"
        ),
        workspace_max=_as_vec3(
            sim_raw.get("workspace_max", [0.55, 0.25, 0.35]), "sim.workspace_max"
        ),
        calibration_offset=_as_vec3(
            sim_raw.get("calibration_offset", [0.025, -0.015, 0.010]), "sim.calibration_offset"
        ),
        scale_error=float(sim_raw.get("scale_error", 0.02)),
        scale_reference=_as_vec3(
            sim_raw.get("scale_reference", [0.40, 0.0, 0.20]), "sim.scale_reference"
        ),
        lidar_noise_std=float(sim_raw.get("lidar_noise_std", 0.003)),
        actuator_noise_std=float(sim_raw.get("actuator_noise_std", 0.001)),
        grasp_tolerance=float(sim_raw.get("grasp_tolerance", 0.010)),
        gripper_open_width=float(sim_raw.get("gripper_open_width", 0.08)),
        gripper_object_width=float(sim_raw.get("gripper_object_width", 0.04)),
        gripper_success_force=float(sim_raw.get("gripper_success_force", 15.0)),
    )

    perception = PerceptionConfig(
        num_readings=int(perc_raw.get("num_readings", 5)),
        sensor_to_arm_rotation=_as_mat3(
            perc_raw.get(
                "sensor_to_arm_rotation",
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ),
            "perception.sensor_to_arm_rotation",
        ),
        sensor_to_arm_translation=_as_vec3(
            perc_raw.get("sensor_to_arm_translation", [0.0, 0.0, 0.0]),
            "perception.sensor_to_arm_translation",
        ),
        max_lidar_range=float(perc_raw.get("max_lidar_range", 2.0)),
    )

    arm = ArmConfig(
        link1_length=float(arm_raw.get("link1_length", 0.20)),
        link2_length=float(arm_raw.get("link2_length", 0.35)),
        link3_length=float(arm_raw.get("link3_length", 0.35)),
        base_height=float(arm_raw.get("base_height", 0.10)),
        ik_damping=float(arm_raw.get("ik_damping", 0.01)),
        ik_max_iters=int(arm_raw.get("ik_max_iters", 200)),
        ik_tolerance=float(arm_raw.get("ik_tolerance", 1.0e-7)),
    )

    safety = SafetyConfig(
        workspace_min=_as_vec3(
            safety_raw.get("workspace_min", [0.05, -0.45, 0.02]), "safety.workspace_min"
        ),
        workspace_max=_as_vec3(
            safety_raw.get("workspace_max", [0.70, 0.45, 0.55]), "safety.workspace_max"
        ),
        max_step_size=float(safety_raw.get("max_step_size", 0.80)),
        max_correction_m=float(safety_raw.get("max_correction_m", 0.10)),
    )

    experience = ExperienceConfig(
        max_size=int(exp_raw.get("max_size", 200)),
    )

    corrector = CorrectorConfig(
        type=str(corr_raw.get("type", "hybrid")),
        bias_process_noise=float(corr_raw.get("bias_process_noise", 1.0e-6)),
        bias_measurement_noise=float(corr_raw.get("bias_measurement_noise", 9.0e-6)),
        bias_initial_variance=float(corr_raw.get("bias_initial_variance", 1.0e-2)),
        gp_length_scale=float(corr_raw.get("gp_length_scale", 0.15)),
        gp_noise_level=float(corr_raw.get("gp_noise_level", 1.0e-5)),
        gp_min_samples=int(corr_raw.get("gp_min_samples", 5)),
        gp_uncertainty_shrink_scale=float(corr_raw.get("gp_uncertainty_shrink_scale", 0.05)),
    )

    controller = ControllerConfig(
        max_attempts=int(ctrl_raw.get("max_attempts", 5)),
    )

    benchmark = BenchmarkConfig(
        num_episodes=int(bench_raw.get("num_episodes", 500)),
        output_plot_path=str(bench_raw.get("output_plot_path", "outputs/learning_curve.png")),
    )

    dataset = DatasetConfig(
        num_episodes=int(ds_raw.get("num_episodes", 2000)),
        dataset_path=str(ds_raw.get("dataset_path", "data/real_sim_dataset.jsonl")),
        nonlinear_sag=float(ds_raw.get("nonlinear_sag", 0.015)),
        outlier_prob=float(ds_raw.get("outlier_prob", 0.05)),
        outlier_scale=float(ds_raw.get("outlier_scale", 0.04)),
        visualization_png=str(
            ds_raw.get("visualization_png", "outputs/system_visualization.png")
        ),
        animation_gif=str(ds_raw.get("animation_gif", "outputs/grasp_animation.gif")),
        animation_episodes=int(ds_raw.get("animation_episodes", 4)),
    )

    cfg = AppConfig(
        seed=int(raw.get("seed", 42)),
        sim=sim,
        perception=perception,
        arm=arm,
        safety=safety,
        experience=experience,
        corrector=corrector,
        controller=controller,
        benchmark=benchmark,
        dataset=dataset,
    )
    cfg.validate()
    return cfg
