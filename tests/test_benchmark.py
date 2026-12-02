"""Benchmark acceptance tests (500 episodes, zero-error non-degradation, hybrid vs bias)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from robot_learning.cli import run_benchmark_episodes
from robot_learning.config import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def test_benchmark_500_episodes_second_try_success_rate() -> None:
    cfg = load_config(CONFIG_PATH)
    metrics = run_benchmark_episodes(cfg, corrector_type="bias", num_episodes=500)
    assert metrics.second_try_success_rate >= 0.90


def test_zero_injected_error_does_not_degrade() -> None:
    cfg = load_config(CONFIG_PATH)
    clean_sim = replace(
        cfg.sim,
        calibration_offset=(0.0, 0.0, 0.0),
        scale_error=0.0,
    )
    clean_cfg = replace(cfg, sim=clean_sim)
    metrics = run_benchmark_episodes(
        clean_cfg, corrector_type="hybrid", num_episodes=100, persistent_corrector=True
    )
    assert metrics.first_try_success_rate >= 0.95
    assert metrics.second_try_success_rate >= 0.99


def test_hybrid_beats_bias_on_position_dependent_distortion() -> None:
    cfg = load_config(CONFIG_PATH)
    distorted_sim = replace(cfg.sim, scale_error=0.10)
    distorted_cfg = replace(cfg, sim=distorted_sim)

    bias_metrics = run_benchmark_episodes(
        distorted_cfg, corrector_type="bias", num_episodes=100, persistent_corrector=True
    )
    hybrid_metrics = run_benchmark_episodes(
        distorted_cfg, corrector_type="hybrid", num_episodes=100, persistent_corrector=True
    )
    assert hybrid_metrics.mean_error_per_attempt[2] < bias_metrics.mean_error_per_attempt[2]
