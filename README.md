# Robotic Arm Grasp-Learning System

A low-memory, deterministic, few-shot online grasp-learning system for a robotic arm equipped with a hand-mounted LiDAR sensor. The system learns from as little as one failed grasp attempt using a Kalman-style constant-bias estimator paired with a Gaussian Process residual model.

## Quick Start (Copy-Paste by OS)

### Windows (PowerShell)
```powershell
git clone https://github.com/za-m-an/robotic_arm.git
cd robotic_arm
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]" pybullet
python the_construct/run_3d_physics_demo.py --episodes 5
```

### Linux
```bash
git clone https://github.com/za-m-an/robotic_arm.git
cd robotic_arm
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]" pybullet
python3 the_construct/run_3d_physics_demo.py --episodes 5
```

### macOS (MacBook)
```bash
git clone https://github.com/za-m-an/robotic_arm.git
cd robotic_arm
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]" pybullet
python3 the_construct/run_3d_physics_demo.py --episodes 5
```

Verify code quality and tests (Linux/macOS):

```bash
./scripts/check.sh
```

## CLI Commands

All commands accept `--config <path>` (defaults to `config.yaml`).

1. **Run a single grasp episode**:
   ```bash
   robot-learning run-episode --seed 42 --corrector hybrid
   ```
2. **Run a seeded benchmark** (500 episodes by default, saves `outputs/learning_curve.png`):
   ```bash
   robot-learning benchmark --episodes 500 --corrector bias
   ```
   Pass `--persistent` to retain learned experience across episodes.
3. **Run the full demo** (1-shot recovery + position-dependent distortion comparison):
   ```bash
   robot-learning demo
   ```
4. **Simulate on a large realistic dataset & generate 3D visuals** (streams 2,000 episodes with nonlinear gravity sag + LiDAR multipath outliers, outputs `data/real_sim_dataset.jsonl`, `outputs/system_visualization.png`, and `outputs/grasp_animation.gif`):
   ```bash
   robot-learning simulate-dataset
   ```

## Architecture & Interfaces

Everything outside `src/robot_learning/sim/` and `src/robot_learning/adapters/` depends strictly on two abstract base classes in `src/robot_learning/interfaces.py`:

- **`ArmInterface`**:
  - `get_joint_state() -> FloatArray`
  - `get_end_effector_pose() -> Pose`
  - `move_to(target_xyz) -> actual_xyz`
  - `close_gripper() -> GripResult`
- **`LidarInterface`**:
  - `measure() -> LidarReading` (`timestamp`, `distance`, `direction`, optional `points`)

### Control Loop (`GraspController`)
1. **Measure & Estimate**: Collect `num_readings` LiDAR samples, transform sensor-to-arm frame, and apply component-wise median filtering (`LidarPerception`).
2. **Correct**: Attempt 1 uses zero correction. Subsequent attempts query `Corrector.predict(object_estimate)` and clamp the magnitude to `safety.max_correction_m`.
3. **Plan & Safety**: Validate finiteness, workspace bounds, step size, and 3-DOF analytic IK reachability (`MotionPlanner`).
4. **Move & Grip**: Execute `arm.move_to(commanded_target)` and `arm.close_gripper()`.
5. **Observe & Learn**: On failure, re-measure the object relative to the gripper with the hand-mounted LiDAR, record the `Attempt` in the bounded FIFO `ExperienceBuffer` (stripping any raw point clouds), and call `corrector.update(attempt)`.

### Correctors (`src/robot_learning/corrector/`)
- **`BiasCorrector`**: Scalar-per-axis Kalman filter estimating constant calibration offset from 1+ samples.
- **`GPCorrector`**: scikit-learn `GaussianProcessRegressor` (RBF + WhiteKernel) with uncertainty shrinkage.
- **`HybridCorrector`**: Uses `BiasCorrector` first (and falls back to bias-only below `gp_min_samples`), then models remaining position-dependent residuals with a GP that shrinks toward the bias estimate when predictive uncertainty is high.

## Writing an Adapter for an External Emulator Website (Step by Step)

1. **Inspect your emulator's API**: Identify endpoints or WebSocket messages for reading joints, reading end-effector pose, commanding Cartesian moves, closing the gripper, and triggering a LiDAR measurement.
2. **Implement a transport or use `HttpEmulatorTransport`**:
   In `src/robot_learning/adapters/external_emulator.py`, `ExternalEmulatorArm` and `ExternalEmulatorLidar` delegate to any object implementing `ExternalEmulatorTransport` (`get_json(path)` and `post_json(path, payload)`).
   Expected JSON payloads:
   - `GET /arm/joints` -> `{"joints": [q0, q1, q2]}`
   - `GET /arm/pose` -> `{"position": [x, y, z], "orientation": [x, y, z, w]}`
   - `POST /arm/move_to` with `{"target_xyz": [x, y, z]}` -> `{"actual_xyz": [x, y, z]}`
   - `POST /arm/grip` -> `{"success": bool, "gripper_width": float, "force": float}`
   - `GET /lidar/measure` -> `{"timestamp": float, "distance": float, "direction": [dx, dy, dz]}`
3. **Custom authentication or WebSockets**: Subclass or replace `HttpEmulatorTransport` in a single new file under `src/robot_learning/adapters/` (e.g. adding API-key headers or translating field names).
4. **Wire into `GraspController`**:
   ```python
   from robot_learning.adapters.external_emulator import (
       ExternalEmulatorArm,
       ExternalEmulatorLidar,
       HttpEmulatorTransport,
   )
   transport = HttpEmulatorTransport("https://your-emulator.example.com/api")
   controller = GraspController(
       config=cfg,
       arm=ExternalEmulatorArm(transport),
       lidar=ExternalEmulatorLidar(transport),
       corrector=HybridCorrector(cfg.corrector),
   )
   outcome = controller.run_episode()
   ```
   No changes to perception, planning, correctors, or controller are required.

## Configuration Options (`config.yaml`)

- `seed`: Global deterministic RNG seed.
- `sim`: `backend` (`numpy` | `pybullet`), `home_position`, `workspace_min`/`workspace_max`, `calibration_offset`, `scale_error`, `scale_reference`, `lidar_noise_std`, `actuator_noise_std`, `grasp_tolerance`, gripper parameters.
- `perception`: `num_readings` (for median filtering), `sensor_to_arm_rotation` (3x3), `sensor_to_arm_translation`, `max_lidar_range`.
- `arm`: `link1_length`, `link2_length`, `link3_length`, `base_height`, IK settings.
- `safety`: `workspace_min`/`workspace_max`, `max_step_size`, `max_correction_m`.
- `experience`: `max_size` (FIFO buffer cap, default 200).
- `corrector`: `type` (`bias` | `gp` | `hybrid`), Kalman noise/variance (`bias_*`), GP kernel/shrinkage (`gp_*`).
- `controller`: `max_attempts`.
- `benchmark`: `num_episodes`, `output_plot_path`.

## Reading the Metrics

- **First-try success rate**: Fraction of episodes succeeding on attempt 1 (zero correction).
- **Second-try success rate**: Cumulative fraction of episodes succeeding on or before attempt 2 (1-shot learning target: >= 90%).
- **Overall success rate**: Fraction of episodes succeeding within `controller.max_attempts`.
- **Mean attempts to success**: Average attempt index at first success among successful episodes.
- **Mean error per attempt**: Mean Euclidean distance (mm) between `actual_end_position` and the ground-truth object position at each attempt index.
