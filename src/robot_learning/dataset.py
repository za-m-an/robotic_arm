"""Realistic dataset generation and streaming simulation replay."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_learning.config import AppConfig
from robot_learning.controller import GraspController
from robot_learning.corrector import BiasCorrector, Corrector, HybridCorrector
from robot_learning.experience import ExperienceBuffer
from robot_learning.metrics import BenchmarkMetrics, EpisodeRecord, compute_metrics
from robot_learning.sim.numpy_sim import NumpyArmSim, NumpyLidarSim, NumpySimWorld
from robot_learning.types import FloatArray, LidarReading


class RealisticSimWorld(NumpySimWorld):
    """Simulates real-world nonlinear compliance sag and LiDAR multipath outliers."""

    def __init__(
        self,
        config: AppConfig,
        seed: int | None = None,
        object_position: FloatArray | None = None,
    ) -> None:
        super().__init__(config, seed=seed)
        if object_position is not None:
            self.reset_episode(object_position=object_position)

    def systematic_error_at(self, target_xyz: FloatArray) -> FloatArray:
        """Constant calibration offset + linear scale + nonlinear radial gravity sag."""
        base_err = super().systematic_error_at(target_xyz)
        rel = target_xyz - self._scale_ref
        radial = math.hypot(float(target_xyz[0]), float(target_xyz[1]))
        sag_z = -self.config.dataset.nonlinear_sag * (radial / 0.50) ** 2
        cross_xy = 0.5 * self.config.dataset.nonlinear_sag * float(rel[1]) * float(rel[0])
        nonlinear = np.array([cross_xy, -cross_xy, sag_z], dtype=np.float64)
        out: FloatArray = base_err + nonlinear
        return out

    def step_lidar(self) -> LidarReading:
        """Sample LiDAR with Gaussian noise plus occasional multipath/glint outlier spikes."""
        reading = super().step_lidar()
        if float(self._rng.random()) < self.config.dataset.outlier_prob:
            spike = self._rng.normal(0.0, self.config.dataset.outlier_scale, size=3)
            vec = reading.distance * reading.direction + spike
            dist = max(float(np.linalg.norm(vec)), 1e-12)
            return LidarReading(
                timestamp=reading.timestamp,
                distance=dist,
                direction=vec / dist,
                points=None,
            )
        return reading


@dataclass(frozen=True)
class DatasetEpisodeEntry:
    """Single episode specification stored in the JSONL dataset."""

    episode_index: int
    seed: int
    object_position: FloatArray


@dataclass(frozen=True)
class DatasetSimulationResult:
    """Results from replaying a dataset through Bias and Hybrid controllers."""

    dataset_path: Path
    num_episodes: int
    bias_metrics: BenchmarkMetrics
    hybrid_metrics: BenchmarkMetrics
    bias_records: list[EpisodeRecord]
    hybrid_records: list[EpisodeRecord]


def generate_dataset(
    config: AppConfig,
    output_path: str | Path | None = None,
    num_episodes: int | None = None,
) -> Path:
    """Stream-generate a large realistic grasp dataset to a JSONL file."""
    out = Path(config.dataset.dataset_path if output_path is None else output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_eps = config.dataset.num_episodes if num_episodes is None else num_episodes

    rng = np.random.default_rng(config.seed)
    ws_min = np.asarray(config.sim.workspace_min, dtype=np.float64)
    ws_max = np.asarray(config.sim.workspace_max, dtype=np.float64)

    with out.open("w", encoding="utf-8") as fh:
        for idx in range(n_eps):
            obj_pos = rng.uniform(ws_min, ws_max)
            row = {
                "episode_index": idx,
                "seed": config.seed + idx,
                "object_position": [round(float(v), 6) for v in obj_pos],
            }
            fh.write(json.dumps(row) + "\n")
    return out


def _run_corrector_on_dataset(
    config: AppConfig,
    dataset_path: Path,
    corrector: Corrector,
) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    shared_exp = ExperienceBuffer(config.experience.max_size)

    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            ep_idx = int(raw["episode_index"])
            ep_seed = int(raw["seed"])
            obj_pos = np.asarray(raw["object_position"], dtype=np.float64)

            world = RealisticSimWorld(config, seed=ep_seed, object_position=obj_pos)
            arm = NumpyArmSim(world)
            lidar = NumpyLidarSim(world)
            controller = GraspController(
                config=config,
                arm=arm,
                lidar=lidar,
                corrector=corrector,
                experience=shared_exp,
            )
            outcome = controller.run_episode()
            records.append(
                EpisodeRecord(
                    episode_index=ep_idx,
                    attempts=outcome.attempts,
                    success=outcome.success,
                    ground_truth_object=world.object_position,
                )
            )
    return records


def simulate_on_dataset(
    config: AppConfig,
    dataset_path: str | Path | None = None,
) -> DatasetSimulationResult:
    """Run Bias-Only and Hybrid correctors online over a generated JSONL dataset."""
    path = Path(config.dataset.dataset_path if dataset_path is None else dataset_path)
    if not path.exists():
        generate_dataset(config, output_path=path)

    bias_records = _run_corrector_on_dataset(
        config, path, BiasCorrector(config.corrector)
    )
    hybrid_records = _run_corrector_on_dataset(
        config,
        path,
        HybridCorrector(
            config.corrector,
            max_buffer_size=config.experience.max_size,
            seed=config.seed,
        ),
    )

    bias_metrics = compute_metrics(bias_records, max_attempts=config.controller.max_attempts)
    hybrid_metrics = compute_metrics(hybrid_records, max_attempts=config.controller.max_attempts)

    return DatasetSimulationResult(
        dataset_path=path,
        num_episodes=len(hybrid_records),
        bias_metrics=bias_metrics,
        hybrid_metrics=hybrid_metrics,
        bias_records=bias_records,
        hybrid_records=hybrid_records,
    )
