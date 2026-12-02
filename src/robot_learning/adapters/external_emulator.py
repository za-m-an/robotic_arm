"""Adapter skeleton for connecting the grasp-learning system to an external emulator API.

To wire this to a web-based or REST/WebSocket robotic arm emulator:
1. Implement `ExternalEmulatorTransport` (or pass a concrete transport using `urllib` / `requests`
   / `httpx`) that sends JSON requests to your emulator endpoints:
   - GET  /arm/joints      -> {"joints": [q0, q1, q2]}
   - GET  /arm/pose        -> {"position": [x, y, z], "orientation": [x, y, z, w]}
   - POST /arm/move_to     <- {"target_xyz": [x, y, z]} -> {"actual_xyz": [x, y, z]}
   - POST /arm/grip        -> {"success": bool, "gripper_width": float, "force": float}
   - GET  /lidar/measure   -> {"timestamp": float, "distance": float, "direction": [dx, dy, dz]}
2. Instantiate `ExternalEmulatorArm(transport)` and `ExternalEmulatorLidar(transport)`.
3. Pass them to `GraspController(arm=..., lidar=..., ...)` with zero changes to core logic.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Protocol

import numpy as np

from robot_learning.interfaces import ArmInterface, LidarInterface
from robot_learning.types import FloatArray, GripResult, LidarReading, Pose


class ExternalEmulatorTransport(Protocol):
    """Transport protocol for communicating with an external emulator service."""

    def get_json(self, path: str) -> dict[str, Any]:
        """Perform a GET request and return parsed JSON."""

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Perform a POST request with JSON payload and return parsed JSON."""


class HttpEmulatorTransport:
    """Minimal standard-library HTTP JSON transport for external emulator APIs."""

    def __init__(self, base_url: str, timeout_s: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def get_json(self, path: str) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return data

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return data


class ExternalEmulatorArm(ArmInterface):
    """ArmInterface adapter backed by an ExternalEmulatorTransport."""

    def __init__(self, transport: ExternalEmulatorTransport) -> None:
        self._transport = transport

    def get_joint_state(self) -> FloatArray:
        resp = self._transport.get_json("/arm/joints")
        return np.asarray(resp["joints"], dtype=np.float64)

    def get_end_effector_pose(self) -> Pose:
        resp = self._transport.get_json("/arm/pose")
        pos = np.asarray(resp["position"], dtype=np.float64)
        ori = np.asarray(resp.get("orientation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
        return Pose(position=pos, orientation=ori)

    def move_to(self, target_xyz: FloatArray) -> FloatArray:
        target = np.asarray(target_xyz, dtype=np.float64)
        resp = self._transport.post_json("/arm/move_to", {"target_xyz": target.tolist()})
        return np.asarray(resp["actual_xyz"], dtype=np.float64)

    def close_gripper(self) -> GripResult:
        resp = self._transport.post_json("/arm/grip", {})
        return GripResult(
            success=bool(resp["success"]),
            gripper_width=float(resp.get("gripper_width", 0.0)),
            force=float(resp.get("force", 0.0)),
            message=str(resp.get("message", "")),
        )


class ExternalEmulatorLidar(LidarInterface):
    """LidarInterface adapter backed by an ExternalEmulatorTransport."""

    def __init__(self, transport: ExternalEmulatorTransport) -> None:
        self._transport = transport

    def measure(self) -> LidarReading:
        resp = self._transport.get_json("/lidar/measure")
        return LidarReading(
            timestamp=float(resp["timestamp"]),
            distance=float(resp["distance"]),
            direction=np.asarray(resp["direction"], dtype=np.float64),
            points=None,
        )
