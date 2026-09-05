"""
client.py — SpotServiceClient, a drop-in stand-in for SpotService that runs
in the main RoboClaw process and forwards every call over HTTP to the real
SpotService living in the `roboclaw-ros-bridge` sidecar (see
roboclaw/embodied/spot/ros_link/__init__.py and server.py for why).

Method-for-method this mirrors SpotService's public surface used by
roboclaw/embodied/spot/tools.py: same names, same async/sync split, same
return shapes (JSON strings, dict | None, str | None). tools.py should not
need to change at all when switching between the two.
"""
from __future__ import annotations

import http.client
import json
import os
from typing import Any


class SpotServiceClientError(Exception):
    pass


class SpotServiceClient:
    def __init__(self, base_url: str | None = None) -> None:
        base_url = base_url or os.environ.get("SPOT_ROS_LINK_URL", "http://127.0.0.1:8765")
        scheme, _, rest = base_url.partition("://")
        self._host, _, port = rest.partition(":")
        self._port = int(port) if port else (443 if scheme == "https" else 80)
        self._optitrack_ready: bool | None = None
        self._optitrack_max_retries: int | None = None

    def _rpc(self, method: str, timeout: float = 125.0, **kwargs: Any) -> Any:
        conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        try:
            body = json.dumps({"method": method, "args": kwargs})
            conn.request("POST", "/rpc", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = json.loads(resp.read())
        finally:
            conn.close()

        if resp.status != 200:
            raise SpotServiceClientError(
                f"{method} failed via ros_link: {payload.get('error', resp.status)}"
            )
        return payload["result"]

    async def _async_rpc(self, method: str, timeout: float = 125.0, **kwargs: Any) -> Any:
        import asyncio
        return await asyncio.to_thread(self._rpc, method, timeout, **kwargs)

    # ------------------------------------------------------------------
    # Base móvel
    # ------------------------------------------------------------------

    async def move_forward(self, distance_m: float = 1.0) -> str:
        return await self._async_rpc("move_forward", distance_m=distance_m)

    async def move_backward(self, distance_m: float = 1.0) -> str:
        return await self._async_rpc("move_backward", distance_m=distance_m)

    async def move_left(self, distance_m: float = 1.0) -> str:
        return await self._async_rpc("move_left", distance_m=distance_m)

    async def move_right(self, distance_m: float = 1.0) -> str:
        return await self._async_rpc("move_right", distance_m=distance_m)

    async def rotate(self, angle_deg: float) -> str:
        return await self._async_rpc("rotate", angle_deg=angle_deg)

    async def navigate_to_pose(self, x: float, y: float, yaw_deg: float = 0.0,
                                frame_id: str = "map", timeout_s: float = 60.0) -> str:
        return await self._async_rpc(
            "navigate_to_pose", timeout=timeout_s + 5,
            x=x, y=y, yaw_deg=yaw_deg, frame_id=frame_id, timeout_s=timeout_s,
        )

    async def get_current_pose(self) -> dict | None:
        return await self._async_rpc("get_current_pose")

    # ------------------------------------------------------------------
    # Pipeline de grasp
    # ------------------------------------------------------------------

    async def segment_object(self, object_name: str, timeout_s: float = 10.0) -> str:
        return await self._async_rpc(
            "segment_object", timeout=timeout_s + 5, object_name=object_name, timeout_s=timeout_s)

    async def generate_grasps(self, timeout_s: float = 15.0) -> str:
        return await self._async_rpc("generate_grasps", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def plan_trajectory(self, timeout_s: float = 20.0) -> str:
        return await self._async_rpc("plan_trajectory", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def execute_grasp(self, close_gripper: bool = True, timeout_s: float = 35.0) -> str:
        return await self._async_rpc(
            "execute_grasp", timeout=timeout_s + 5,
            close_gripper=close_gripper, timeout_s=timeout_s,
        )

    async def move_to_home(self, timeout_s: float = 35.0) -> str:
        return await self._async_rpc("move_to_home", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def move_arm_to_observe(self, timeout_s: float = 35.0) -> str:
        return await self._async_rpc(
            "move_arm_to_observe", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def move_arm_to_carry(self, timeout_s: float = 35.0) -> str:
        return await self._async_rpc(
            "move_arm_to_carry", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def get_arm_pose(self) -> dict | None:
        return await self._async_rpc("get_arm_pose", timeout=10.0)

    async def arm_go_to_pose(
        self, x: float, y: float, z: float,
        roll_deg: float = 0.0, pitch_deg: float = 0.0, yaw_deg: float = 0.0,
        frame_id: str = "body", timeout_s: float = 35.0,
    ) -> str:
        return await self._async_rpc(
            "arm_go_to_pose", timeout=timeout_s + 5,
            x=x, y=y, z=z, roll_deg=roll_deg, pitch_deg=pitch_deg, yaw_deg=yaw_deg,
            frame_id=frame_id, timeout_s=timeout_s,
        )

    async def arm_move_cartesian(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                                  timeout_s: float = 35.0) -> str:
        return await self._async_rpc(
            "arm_move_cartesian", timeout=timeout_s + 5, dx=dx, dy=dy, dz=dz, timeout_s=timeout_s)

    async def arm_rotate_ee(self, droll_deg: float = 0.0, dpitch_deg: float = 0.0,
                             dyaw_deg: float = 0.0, timeout_s: float = 35.0) -> str:
        return await self._async_rpc(
            "arm_rotate_ee", timeout=timeout_s + 5,
            droll_deg=droll_deg, dpitch_deg=dpitch_deg, dyaw_deg=dyaw_deg, timeout_s=timeout_s,
        )

    async def open_gripper(self, timeout_s: float = 5.0) -> str:
        return await self._async_rpc("open_gripper", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def close_gripper(self, timeout_s: float = 5.0) -> str:
        return await self._async_rpc("close_gripper", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def verify_grasp_optitrack(self) -> str:
        return await self._async_rpc("verify_grasp_optitrack", timeout=30.0)

    # ------------------------------------------------------------------
    # Câmera / percepção — síncronos em SpotService, síncronos aqui também
    # ------------------------------------------------------------------

    def get_camera_jpeg_b64(self, quality: int = 80) -> str | None:
        return self._rpc("get_camera_jpeg_b64", quality=quality)

    def camera_status(self) -> str:
        return self._rpc("camera_status")

    # ------------------------------------------------------------------
    # Config — buscada uma vez do lado servidor e cacheada (estática pela
    # vida do processo, igual ao SpotService original, que também só lê o
    # manifest uma vez no __init__).
    # ------------------------------------------------------------------

    @property
    def optitrack_ready(self) -> bool:
        if self._optitrack_ready is None:
            self._optitrack_ready = bool(self._rpc("optitrack_ready"))
        return self._optitrack_ready

    @property
    def optitrack_max_retries(self) -> int:
        if self._optitrack_max_retries is None:
            self._optitrack_max_retries = int(self._rpc("optitrack_max_retries"))
        return self._optitrack_max_retries

    def shutdown(self) -> None:
        pass
