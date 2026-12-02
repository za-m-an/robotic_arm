"""Unit tests for perception, planner/IK, experience, correctors, config, and safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robot_learning.config import (
    AppConfig,
    ArmConfig,
    CorrectorConfig,
    PerceptionConfig,
    SafetyConfig,
    SimConfig,
    load_config,
)
from robot_learning.controller import clamp_correction
from robot_learning.corrector import BiasCorrector, GPCorrector, HybridCorrector
from robot_learning.experience import ExperienceBuffer
from robot_learning.perception import LidarPerception
from robot_learning.planner import (
    ArmKinematics,
    MotionPlanner,
    SafetyViolationError,
    UnreachableTargetError,
)
from robot_learning.types import Attempt, LidarReading, Pose


def _make_attempt(
    idx: int,
    obj_est: list[float],
    target: list[float],
    actual: list[float],
    error_vec: list[float],
    success: bool = False,
) -> Attempt:
    return Attempt(
        attempt_index=idx,
        arm_pose=Pose(position=np.array([0.15, 0.0, 0.30])),
        joint_angles=np.array([0.0, 0.1, -0.2]),
        lidar_reading=LidarReading(
            timestamp=float(idx),
            distance=0.3,
            direction=np.array([1.0, 0.0, 0.0]),
            points=np.ones((4, 3)),
        ),
        object_estimate=np.array(obj_est, dtype=np.float64),
        commanded_target=np.array(target, dtype=np.float64),
        actual_end_position=np.array(actual, dtype=np.float64),
        success=success,
        error_vector=np.array(error_vec, dtype=np.float64),
        timestamp=float(idx),
    )


def test_perception_transform_and_median_filter() -> None:
    cfg = PerceptionConfig(
        num_readings=5,
        sensor_to_arm_rotation=(
            (0.0, -1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        sensor_to_arm_translation=(0.01, 0.02, 0.03),
        max_lidar_range=2.0,
    )
    perc = LidarPerception(cfg)
    # 90-degree Z rotation: sensor (1, 0, 0) -> arm (0, 1, 0), plus translation (0.01, 0.02, 0.03)
    good = LidarReading(timestamp=1.0, distance=0.5, direction=np.array([1.0, 0.0, 0.0]))
    outlier = LidarReading(timestamp=1.1, distance=1.8, direction=np.array([0.0, 1.0, 0.0]))
    rel, rep = perc.readings_to_relative_arm([good, good, outlier, good, good])
    expected = np.array([0.01, 0.52, 0.03])
    np.testing.assert_allclose(rel, expected, atol=1e-9)
    assert rep.points is None


def test_ik_round_trip_and_unreachable() -> None:
    kin = ArmKinematics(ArmConfig(), SafetyConfig())
    targets = [
        np.array([0.35, 0.0, 0.20]),
        np.array([0.45, -0.20, 0.30]),
        np.array([0.25, 0.15, 0.10]),
    ]
    for target in targets:
        joints = kin.inverse_kinematics(target)
        fk = kin.forward_kinematics(joints)
        np.testing.assert_allclose(fk, target, atol=1e-6)

    with pytest.raises(UnreachableTargetError):
        kin.inverse_kinematics(np.array([1.5, 0.0, 0.3]))


def test_experience_buffer_eviction_and_json_roundtrip(tmp_path: Path) -> None:
    buf = ExperienceBuffer(max_size=3)
    for i in range(5):
        att = _make_attempt(
            idx=i + 1,
            obj_est=[0.4, 0.0, 0.2],
            target=[0.4, 0.0, 0.2],
            actual=[0.42, 0.0, 0.2],
            error_vec=[0.02, 0.0, 0.0],
        )
        assert att.lidar_reading.points is None
        buf.add(att)

    assert len(buf) == 3
    assert [a.attempt_index for a in buf.get_all()] == [3, 4, 5]

    json_path = tmp_path / "exp.json"
    buf.save_json(json_path)
    loaded = ExperienceBuffer.load_json(json_path)
    assert len(loaded) == 3
    assert [a.attempt_index for a in loaded.get_all()] == [3, 4, 5]
    np.testing.assert_allclose(
        loaded.get_all()[0].error_vector, np.array([0.02, 0.0, 0.0])
    )


def test_bias_corrector_one_shot_convergence() -> None:
    corr = BiasCorrector(CorrectorConfig())
    att = _make_attempt(
        idx=1,
        obj_est=[0.40, 0.00, 0.20],
        target=[0.40, 0.00, 0.20],
        actual=[0.425, -0.015, 0.210],
        error_vec=[0.025, -0.015, 0.010],
    )
    corr.update(att)
    pred = corr.predict(np.array([0.45, 0.10, 0.25]))
    np.testing.assert_allclose(pred, np.array([-0.025, 0.015, -0.010]), atol=1e-4)
    assert np.all(corr.uncertainty(np.array([0.45, 0.10, 0.25])) < 0.005)


def test_gp_predictions_and_uncertainty_shrinkage() -> None:
    gp = GPCorrector(CorrectorConfig(gp_uncertainty_shrink_scale=0.05), seed=42)
    for i in range(6):
        pos = np.array([0.30 + 0.04 * i, 0.0, 0.20])
        err = np.array([0.02 + 0.05 * (pos[0] - 0.40), -0.01, 0.01])
        att = _make_attempt(
            idx=i + 1,
            obj_est=pos.tolist(),
            target=pos.tolist(),
            actual=(pos + err).tolist(),
            error_vec=err.tolist(),
        )
        gp.update(att)

    near_pos = np.array([0.38, 0.0, 0.20])
    far_pos = np.array([2.50, 2.50, 2.50])
    unc_near = gp.uncertainty(near_pos)
    unc_far = gp.uncertainty(far_pos)
    assert np.all(unc_far > unc_near)

    pred_far = gp.predict(far_pos)
    assert float(np.linalg.norm(pred_far)) < 0.01


def test_hybrid_fallback_to_bias_below_min_samples() -> None:
    cfg = CorrectorConfig(gp_min_samples=5)
    hybrid = HybridCorrector(cfg, seed=42)
    bias = BiasCorrector(cfg)

    for i in range(3):
        att = _make_attempt(
            idx=i + 1,
            obj_est=[0.35 + 0.05 * i, 0.0, 0.20],
            target=[0.35 + 0.05 * i, 0.0, 0.20],
            actual=[0.375 + 0.05 * i, -0.015, 0.210],
            error_vec=[0.025, -0.015, 0.010],
        )
        hybrid.update(att)
        bias.update(att)

    query = np.array([0.50, 0.10, 0.25])
    np.testing.assert_allclose(hybrid.predict(query), bias.predict(query), atol=1e-12)


def test_config_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        SimConfig(backend="invalid").validate()
    with pytest.raises(ValueError):
        SimConfig(workspace_min=(0.5, 0.0, 0.0), workspace_max=(0.4, 0.1, 0.1)).validate()
    with pytest.raises(ValueError):
        CorrectorConfig(type="neural_net").validate()
    with pytest.raises(ValueError):
        AppConfig(seed=-1).validate()

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("seed: -5\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_yaml)


def test_safety_checks_and_clamp() -> None:
    planner = MotionPlanner(ArmConfig(), SafetyConfig(max_step_size=0.20))
    with pytest.raises(SafetyViolationError):
        planner.validate_target(np.array([np.nan, 0.0, 0.2]))
    with pytest.raises(SafetyViolationError):
        planner.validate_target(np.array([0.90, 0.0, 0.2]))
    with pytest.raises(SafetyViolationError):
        planner.validate_target(
            np.array([0.50, 0.0, 0.2]), current_xyz=np.array([0.15, 0.0, 0.2])
        )

    clamped = clamp_correction(np.array([0.30, 0.0, 0.0]), max_magnitude=0.10)
    np.testing.assert_allclose(clamped, np.array([0.10, 0.0, 0.0]), atol=1e-12)
