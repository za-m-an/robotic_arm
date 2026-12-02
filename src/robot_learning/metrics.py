"""Evaluation metrics and learning-curve plotting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robot_learning.types import Attempt, FloatArray


@dataclass(frozen=True)
class EpisodeRecord:
    """Episode outcome paired with optional ground-truth object position for evaluation."""

    episode_index: int
    attempts: list[Attempt]
    success: bool
    ground_truth_object: FloatArray | None = None

    @property
    def attempts_to_success(self) -> int | None:
        for a in self.attempts:
            if a.success:
                return a.attempt_index
        return None


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Aggregated grasp-learning metrics across episodes."""

    num_episodes: int
    first_try_success_rate: float
    second_try_success_rate: float
    overall_success_rate: float
    mean_attempts_to_success: float
    mean_error_per_attempt: dict[int, float]
    cumulative_success_per_attempt: dict[int, float]


def compute_metrics(records: list[EpisodeRecord], max_attempts: int) -> BenchmarkMetrics:
    """Compute success rates, mean error per attempt, and attempts-to-success."""
    if not records:
        raise ValueError("Cannot compute metrics from empty episode list")

    n = len(records)
    first_try = sum(1 for r in records if r.attempts_to_success == 1) / n
    second_try = sum(
        1 for r in records if r.attempts_to_success is not None and r.attempts_to_success <= 2
    ) / n
    overall = sum(1 for r in records if r.success) / n

    succ_counts = [r.attempts_to_success for r in records if r.attempts_to_success is not None]
    mean_attempts = float(np.mean(succ_counts)) if succ_counts else float("nan")

    errors_by_attempt: dict[int, list[float]] = defaultdict(list)
    for rec in records:
        for att in rec.attempts:
            if rec.ground_truth_object is not None:
                err = float(np.linalg.norm(att.actual_end_position - rec.ground_truth_object))
            else:
                err = float(np.linalg.norm(att.error_vector))
            errors_by_attempt[att.attempt_index].append(err)

    mean_error_per_attempt = {
        idx: float(np.mean(vals)) for idx, vals in sorted(errors_by_attempt.items())
    }

    cumulative_success_per_attempt: dict[int, float] = {}
    for idx in range(1, max_attempts + 1):
        cumulative_success_per_attempt[idx] = (
            sum(
                1
                for r in records
                if r.attempts_to_success is not None and r.attempts_to_success <= idx
            )
            / n
        )

    return BenchmarkMetrics(
        num_episodes=n,
        first_try_success_rate=first_try,
        second_try_success_rate=second_try,
        overall_success_rate=overall,
        mean_attempts_to_success=mean_attempts,
        mean_error_per_attempt=mean_error_per_attempt,
        cumulative_success_per_attempt=cumulative_success_per_attempt,
    )


def plot_learning_curve(
    metrics: BenchmarkMetrics,
    output_path: str | Path,
    comparison: tuple[str, BenchmarkMetrics, str, BenchmarkMetrics] | None = None,
) -> Path:
    """Save a learning-curve figure (position error and success rate vs. attempt index)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_err, ax_succ) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=130)

    if comparison is None:
        attempts_err = sorted(metrics.mean_error_per_attempt.keys())
        errs_mm = [metrics.mean_error_per_attempt[k] * 1000.0 for k in attempts_err]
        ax_err.plot(attempts_err, errs_mm, marker="o", linewidth=2, label="Mean Error")

        attempts_s = sorted(metrics.cumulative_success_per_attempt.keys())
        succ_pct = [metrics.cumulative_success_per_attempt[k] * 100.0 for k in attempts_s]
        ax_succ.plot(attempts_s, succ_pct, marker="s", linewidth=2, label="Cumulative Success")
    else:
        name_a, met_a, name_b, met_b = comparison
        for label, met, marker in [(name_a, met_a, "o"), (name_b, met_b, "^")]:
            a_err = sorted(met.mean_error_per_attempt.keys())
            e_mm = [met.mean_error_per_attempt[k] * 1000.0 for k in a_err]
            ax_err.plot(a_err, e_mm, marker=marker, linewidth=2, label=label)

            a_s = sorted(met.cumulative_success_per_attempt.keys())
            s_pct = [met.cumulative_success_per_attempt[k] * 100.0 for k in a_s]
            ax_succ.plot(a_s, s_pct, marker=marker, linewidth=2, label=label)

    ax_err.set_title("Position Error vs. Attempt")
    ax_err.set_xlabel("Attempt Number")
    ax_err.set_ylabel("Mean Position Error (mm)")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend()

    ax_succ.set_title("Cumulative Success Rate vs. Attempt")
    ax_succ.set_xlabel("Attempt Number")
    ax_succ.set_ylabel("Success Rate (%)")
    ax_succ.set_ylim(-5.0, 105.0)
    ax_succ.grid(True, alpha=0.3)
    ax_succ.legend()

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
