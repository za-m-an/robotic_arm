"""Tests for realistic dataset generation, replay, and visualizations."""

from __future__ import annotations

from pathlib import Path

from robot_learning.config import load_config
from robot_learning.dataset import generate_dataset, simulate_on_dataset
from robot_learning.visualize import render_grasp_animation, render_system_visualization

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def test_dataset_generation_replay_and_visuals(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    ds_path = tmp_path / "test_dataset.jsonl"
    png_path = tmp_path / "viz.png"
    gif_path = tmp_path / "anim.gif"

    generated = generate_dataset(cfg, output_path=ds_path, num_episodes=40)
    assert generated.exists()
    lines = generated.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 40

    result = simulate_on_dataset(cfg, dataset_path=generated)
    assert result.num_episodes == 40
    assert result.hybrid_metrics.second_try_success_rate >= 0.90
    assert (
        result.hybrid_metrics.mean_error_per_attempt[2]
        < result.bias_metrics.mean_error_per_attempt[2]
    )

    saved_png = render_system_visualization(cfg, result, output_path=png_path)
    saved_gif = render_grasp_animation(cfg, output_path=gif_path, num_episodes=2)
    assert saved_png.exists() and saved_png.stat().st_size > 0
    assert saved_gif.exists() and saved_gif.stat().st_size > 0
