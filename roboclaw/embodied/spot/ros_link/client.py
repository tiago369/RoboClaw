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

        # Gates de verificação da tarefa em curso — puramente locais ao
        # processo do agente (gateway/cli), não estado do robô: tools.py e
        # agent/loop.py leem/escrevem estes atributos diretamente (não via
        # _rpc), então não há necessidade de sincronizar com o SpotService
        # remoto no ros-bridge. Precisam existir aqui com o mesmo default de
        # SpotService.__init__ (service.py) — sem isso, ler o atributo antes
        # da primeira escrita (ex: um turno que nunca chama execute_grasp ou
        # go_to_location contra um lugar stale) estoura AttributeError, já
        # que SpotServiceClient nunca os declarava.
        self.pending_scene_verification: str | None = None
        self.pending_grasp_verification: str | None = None
        self.object_not_found: str | None = None
        self.failed_grasp: str | None = None

    # `method` é só posicional (/) para que um argumento RPC também chamado
    # `method` (ex.: relocalize(method="auto")) vá para **kwargs sem colidir.
    def _rpc(self, method: str, /, timeout: float = 125.0, **kwargs: Any) -> Any:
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

    async def _async_rpc(self, method: str, /, timeout: float = 125.0, **kwargs: Any) -> Any:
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
            "navigate_to_pose", timeout=timeout_s + 15,  # + aceite (5s) + cancel (5s) no servidor
            x=x, y=y, yaw_deg=yaw_deg, frame_id=frame_id, timeout_s=timeout_s,
        )

    async def get_current_pose(self) -> dict | None:
        return await self._async_rpc("get_current_pose")

    async def localization_status(self) -> dict:
        return await self._async_rpc("localization_status", timeout=30.0)

    async def relocalize(self, method: str = "auto", x: float | None = None,
                         y: float | None = None, yaw_deg: float | None = None) -> dict:
        # auto = local (~35s) + global (~18s de giro + etapa fina ~10s) + medições
        return await self._async_rpc(
            "relocalize", timeout=180.0, method=method, x=x, y=y, yaw_deg=yaw_deg,
        )

    # ------------------------------------------------------------------
    # Pipeline de grasp
    # ------------------------------------------------------------------

    async def segment_object(self, object_name: str, timeout_s: float = 90.0) -> str:
        # O servidor repete o Gemini por até 90 s (service._SEGMENTATION_BUDGET_S), e a
        # última chamada pode começar no limite e levar timeout_s.
        return await self._async_rpc(
            "segment_object", timeout=90 + timeout_s + 5, object_name=object_name, timeout_s=timeout_s)

    async def generate_grasps(self, timeout_s: float = 300.0) -> str:
        return await self._async_rpc("generate_grasps", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def plan_trajectory(self, timeout_s: float = 90.0) -> str:
        return await self._async_rpc("plan_trajectory", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def execute_grasp(self, close_gripper: bool = True, timeout_s: float = 45.0) -> str:
        return await self._async_rpc(
            "execute_grasp", timeout=timeout_s + 5,
            close_gripper=close_gripper, timeout_s=timeout_s,
        )

    def capture_place_target(self, target_name: str) -> str:
        return self._rpc("capture_place_target", target_name=target_name)

    def check_stack(self, object_name: str) -> str:
        return self._rpc("check_stack", object_name=object_name)

    def capture_held_object(self) -> str:
        return self._rpc("capture_held_object")

    async def plan_place(self, clearance_m: float = 0.03, timeout_s: float = 90.0) -> str:
        return await self._async_rpc(
            "plan_place", timeout=timeout_s + 5, clearance_m=clearance_m, timeout_s=timeout_s)

    async def place_on_surface(self, surface: str = "table", clearance_m: float = 0.03,
                               timeout_s: float = 35.0) -> str:
        # home + descent + open + retreat + home: up to ~4 arm moves of timeout_s each
        return await self._async_rpc("place_on_surface", timeout=4 * timeout_s + 10,
                                     surface=surface, clearance_m=clearance_m, timeout_s=timeout_s)

    async def move_to_home(self, timeout_s: float = 35.0) -> str:
        return await self._async_rpc("move_to_home", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def move_arm_to_observe(self, surface: str = "table", timeout_s: float = 35.0) -> str:
        return await self._async_rpc(
            "move_arm_to_observe", timeout=timeout_s + 5, surface=surface, timeout_s=timeout_s)

    async def move_arm_to_carry(self, timeout_s: float = 35.0) -> str:
        return await self._async_rpc(
            "move_arm_to_carry", timeout=timeout_s + 5, timeout_s=timeout_s)

    async def gripper_state(self) -> dict:
        return await self._async_rpc("gripper_state", timeout=10.0)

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
        # carry (35s) + 2 lookups de TF (2s cada) + settle (1s), com folga
        return await self._async_rpc("verify_grasp_optitrack", timeout=50.0)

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
