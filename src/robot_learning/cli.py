"""Command-line interface for running episodes, benchmarks, and demos."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from robot_learning.config import AppConfig, load_config
from robot_learning.controller import GraspController
from robot_learning.corrector import BiasCorrector, Corrector, GPCorrector, HybridCorrector
from robot_learning.experience import ExperienceBuffer
from robot_learning.metrics import (
    BenchmarkMetrics,
    EpisodeRecord,
    compute_metrics,
    plot_learning_curve,
)
from robot_learning.sim.numpy_sim import NumpyArmSim, NumpyLidarSim, NumpySimWorld


def build_corrector(
    config: AppConfig, kind: str | None = None, seed: int | None = None
) -> Corrector:
    """Instantiate the requested corrector type from config."""
    corr_type = config.corrector.type if kind is None else kind
    eff_seed = config.seed if seed is None else seed
    if corr_type == "bias":
        return BiasCorrector(config.corrector)
    if corr_type == "gp":
        return GPCorrector(
            config.corrector, max_buffer_size=config.experience.max_size, seed=eff_seed
        )
    if corr_type == "hybrid":
        return HybridCorrector(
            config.corrector, max_buffer_size=config.experience.max_size, seed=eff_seed
        )
    raise ValueError(f"Unknown corrector type: {corr_type!r}")


def run_benchmark_episodes(
    config: AppConfig,
    corrector_type: str,
    num_episodes: int | None = None,
    persistent_corrector: bool = False,
) -> BenchmarkMetrics:
    """Run `num_episodes` seeded episodes and return aggregated metrics."""
    n_episodes = config.benchmark.num_episodes if num_episodes is None else num_episodes
    records: list[EpisodeRecord] = []
    shared_corrector = build_corrector(config, kind=corrector_type, seed=config.seed)
    shared_exp = ExperienceBuffer(config.experience.max_size)

    for ep in range(n_episodes):
        ep_seed = config.seed + ep
        world = NumpySimWorld(config, seed=ep_seed)
        arm = NumpyArmSim(world)
        lidar = NumpyLidarSim(world)
        corrector = (
            shared_corrector
            if persistent_corrector
            else build_corrector(config, kind=corrector_type, seed=ep_seed)
        )
        exp = shared_exp if persistent_corrector else ExperienceBuffer(config.experience.max_size)
        controller = GraspController(
            config=config, arm=arm, lidar=lidar, corrector=corrector, experience=exp
        )
        outcome = controller.run_episode()
        records.append(
            EpisodeRecord(
                episode_index=ep,
                attempts=outcome.attempts,
                success=outcome.success,
                ground_truth_object=world.object_position,
            )
        )
    return compute_metrics(records, max_attempts=config.controller.max_attempts)


def _print_metrics(label: str, metrics: BenchmarkMetrics) -> None:
    print(f"=== {label} ({metrics.num_episodes} episodes) ===")
    print(f"  First-try success rate : {metrics.first_try_success_rate * 100:.2f}%")
    print(f"  Second-try success rate: {metrics.second_try_success_rate * 100:.2f}%")
    print(f"  Overall success rate   : {metrics.overall_success_rate * 100:.2f}%")
    print(f"  Mean attempts to succ. : {metrics.mean_attempts_to_success:.3f}")
    for idx, err in metrics.mean_error_per_attempt.items():
        print(f"  Attempt {idx} mean error   : {err * 1000:.2f} mm")


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the `robot-learning` CLI."""
    parser = argparse.ArgumentParser(description="Robotic arm grasp-learning system")
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ep = sub.add_parser("run-episode", help="Run a single grasp episode")
    p_ep.add_argument("--seed", type=int, default=None, help="Override random seed")
    p_ep.add_argument("--corrector", choices=["bias", "gp", "hybrid"], default=None)

    p_bench = sub.add_parser("benchmark", help="Run seeded multi-episode benchmark")
    p_bench.add_argument("--episodes", type=int, default=None, help="Number of episodes")
    p_bench.add_argument("--corrector", choices=["bias", "gp", "hybrid"], default=None)
    p_bench.add_argument("--persistent", action="store_true", help="Keep corrector across episodes")
    p_bench.add_argument("--output", type=Path, default=None, help="Learning curve PNG path")

    p_demo = sub.add_parser("demo", help="Run 1-shot + position-dependent distortion demo")
    p_demo.add_argument("--output", type=Path, default=None, help="Learning curve PNG path")

    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "run-episode":
        ep_seed = config.seed if args.seed is None else args.seed
        corr_type = config.corrector.type if args.corrector is None else args.corrector
        world = NumpySimWorld(config, seed=ep_seed)
        arm = NumpyArmSim(world)
        lidar = NumpyLidarSim(world)
        corrector = build_corrector(config, kind=corr_type, seed=ep_seed)
        controller = GraspController(config=config, arm=arm, lidar=lidar, corrector=corrector)
        outcome = controller.run_episode()
        print(f"Episode success={outcome.success}, attempts={len(outcome.attempts)}")
        for att in outcome.attempts:
            print(
                f"  Attempt {att.attempt_index}: success={att.success}, "
                f"target={att.commanded_target.round(4).tolist()}, "
                f"actual={att.actual_end_position.round(4).tolist()}"
            )
        return 0

    if args.command == "benchmark":
        corr_type = config.corrector.type if args.corrector is None else args.corrector
        metrics = run_benchmark_episodes(
            config,
            corrector_type=corr_type,
            num_episodes=args.episodes,
            persistent_corrector=args.persistent,
        )
        _print_metrics(f"Benchmark ({corr_type})", metrics)
        out_path = (
            args.output if args.output is not None else Path(config.benchmark.output_plot_path)
        )
        saved = plot_learning_curve(metrics, out_path)
        print(f"Saved learning curve to {saved}")
        return 0

    if args.command == "demo":
        one_shot_metrics = run_benchmark_episodes(
            config, corrector_type="bias", num_episodes=config.benchmark.num_episodes
        )
        _print_metrics("1-Shot Recovery (Default Config)", one_shot_metrics)

        distorted_sim = replace(config.sim, scale_error=0.10)
        distorted_cfg = replace(config, sim=distorted_sim)
        bias_dist = run_benchmark_episodes(
            distorted_cfg, corrector_type="bias", num_episodes=100, persistent_corrector=True
        )
        hybrid_dist = run_benchmark_episodes(
            distorted_cfg, corrector_type="hybrid", num_episodes=100, persistent_corrector=True
        )
        _print_metrics("Position-Dependent Distortion: Bias-Only", bias_dist)
        _print_metrics("Position-Dependent Distortion: Hybrid", hybrid_dist)

        out_path = (
            args.output if args.output is not None else Path(config.benchmark.output_plot_path)
        )
        saved = plot_learning_curve(
            one_shot_metrics,
            out_path,
            comparison=("Bias-Only (Distorted)", bias_dist, "Hybrid (Distorted)", hybrid_dist),
        )
        print(f"Saved demo learning curve to {saved}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
