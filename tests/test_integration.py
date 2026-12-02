"""Integration, determinism, and hardware-interface tests."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from robot_learning.config import load_config
from robot_learning.controller import GraspController
from robot_learning.corrector import BiasCorrector, HybridCorrector
from robot_learning.interfaces import ArmInterface, LidarInterface
from robot_learning.sim.numpy_sim import NumpyArmSim, NumpyLidarSim, NumpySimWorld
from robot_learning.types import FloatArray, GripResult, LidarReading, Pose

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def test_episode_succeeds_by_attempt_two() -> None:
    cfg = load_config(CONFIG_PATH)
    world = NumpySimWorld(cfg, seed=cfg.seed)
    controller = GraspController(
        config=cfg,
        arm=NumpyArmSim(world),
        lidar=NumpyLidarSim(world),
        corrector=BiasCorrector(cfg.corrector),
    )
    outcome = controller.run_episode()
    assert outcome.success is True
    assert outcome.attempts_to_success == 2
    # Attempt 1 must use zero correction.
    np.testing.assert_allclose(
        outcome.attempts[0].commanded_target,
        outcome.attempts[0].object_estimate,
        atol=1e-12,
    )


def test_determinism_same_seed_identical_results() -> None:
    cfg = load_config(CONFIG_PATH)

    def run_once() -> tuple[bool, list[FloatArray]]:
        world = NumpySimWorld(cfg, seed=12345)
        ctrl = GraspController(
            config=cfg,
            arm=NumpyArmSim(world),
            lidar=NumpyLidarSim(world),
            corrector=HybridCorrector(cfg.corrector, seed=12345),
        )
        res = ctrl.run_episode()
        return res.success, [a.actual_end_position for a in res.attempts]

    succ_a, pos_a = run_once()
    succ_b, pos_b = run_once()
    assert succ_a == succ_b
    assert len(pos_a) == len(pos_b)
    for pa, pb in zip(pos_a, pos_b, strict=True):
        np.testing.assert_array_equal(pa, pb)


def test_stop_flag_aborts_loop() -> None:
    cfg = load_config(CONFIG_PATH)
    world = NumpySimWorld(cfg, seed=42)
    stop_event = threading.Event()
    stop_event.set()
    ctrl = GraspController(
        config=cfg,
        arm=NumpyArmSim(world),
        lidar=NumpyLidarSim(world),
        corrector=BiasCorrector(cfg.corrector),
        stop_event=stop_event,
    )
    outcome = ctrl.run_episode()
    assert outcome.aborted is True
    assert outcome.success is False
    assert outcome.attempts == []


class _DummyArm(ArmInterface):
    def __init__(self) -> None:
        self._pos = np.array([0.15, 0.0, 0.30], dtype=np.float64)
        self._obj = np.array([0.40, 0.05, 0.20], dtype=np.float64)
        self._offset = np.array([0.02, -0.01, 0.0], dtype=np.float64)

    def get_joint_state(self) -> FloatArray:
        return np.zeros(3, dtype=np.float64)

    def get_end_effector_pose(self) -> Pose:
        return Pose(position=self._pos.copy())

    def move_to(self, target_xyz: FloatArray) -> FloatArray:
        self._pos = np.asarray(target_xyz, dtype=np.float64) + self._offset
        out: FloatArray = self._pos.copy()
        return out

    def close_gripper(self) -> GripResult:
        ok = float(np.linalg.norm(self._pos - self._obj)) < 0.010
        return GripResult(success=ok, gripper_width=0.04 if ok else 0.0, force=15.0 if ok else 0.0)


class _DummyLidar(LidarInterface):
    def __init__(self, arm: _DummyArm) -> None:
        self._arm = arm
        self._t = 0.0

    def measure(self) -> LidarReading:
        self._t += 0.01
        rel = self._arm._obj - self._arm._pos
        dist = float(np.linalg.norm(rel))
        return LidarReading(timestamp=self._t, distance=dist, direction=rel / dist)


def test_dummy_adapter_runs_controller_end_to_end() -> None:
    cfg = load_config(CONFIG_PATH)
    arm = _DummyArm()
    lidar = _DummyLidar(arm)
    ctrl = GraspController(
        config=cfg,
        arm=arm,
        lidar=lidar,
        corrector=BiasCorrector(cfg.corrector),
    )
    outcome = ctrl.run_episode()
    assert outcome.success is True
    assert outcome.attempts_to_success == 2
