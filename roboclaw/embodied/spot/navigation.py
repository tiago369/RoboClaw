"""
navigation.py
==============
Navigator — navegação autônoma via Nav2 (/navigate_to_pose) com checagem de
localização antes de sair e depois de chegar.

Extraído de SpotService (service.py, limite de 1000 linhas). Por que a
checagem de localização mora aqui: no teste a seco (2026-09-25), com uma pose
errada de 0,8 m e 25°, o Nav2 reportou SUCCEEDED com o robô fisicamente a
~1,3 m do lugar certo — uma falha silenciosa. Só a aderência do laser ao
mapa (LocalizationMonitor) revela isso, então:
  - antes de sair: localização degradada → navegação recusada (o robô não
    anda "cego", e a geofence, que depende da pose, não é enganada);
  - depois de chegar: localização degradada → erro, mesmo com SUCCEEDED.

motion_block() aplica a mesma regra aos movimentos manuais da base
(move_*/rotate) em SpotService, e é também onde o braço estendido por uma
manipulação volta à pose de carry antes de a base andar (navegação +
manipulação na mesma tarefa: pegar um objeto e levá-lo a outro lugar).
"""
from __future__ import annotations

import asyncio
import json
import math
from typing import Any

from roboclaw.embodied.spot.failures import FailureCategory

# action_msgs/GoalStatus — só os estados terminais que get_result_async devolve.
_GOAL_STATUS_NAMES = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}


class Navigator:
    """Colabora com SpotService (nó, _safety_bounds, _await_future) e com um
    LocalizationMonitor."""

    def __init__(self, service: Any, monitor: Any) -> None:
        self._svc = service
        self._monitor = monitor

    async def motion_block(self) -> str | None:
        """Resposta JSON de erro se a base não pode se mover — localização
        degradada, ou braço estendido que não voltou à pose de carry — ou
        None se pode mover (com o braço já em carry, se tinha sido estendido)."""
        status = await self._monitor.status()
        if status["verdict"] != "ok":
            return _localization_error(
                f"Movimento recusado: localização degradada ({status['reason']})", status)
        return await self._svc._arm_pose.carry_for_base_motion()

    async def navigate_to_pose(self, x: float, y: float, yaw_deg: float = 0.0,
                               frame_id: str = "map", timeout_s: float = 60.0) -> str:
        svc = self._svc
        svc._ensure_ready()

        in_bounds, reason = svc._safety_bounds.check(x, y)
        if not in_bounds:
            return json.dumps({
                "status": "error",
                "action": "navigate_to_pose",
                "failure_category": FailureCategory.OUT_OF_BOUNDS,
                "error": f"Navegação bloqueada pelo geofence de segurança: {reason}",
            })

        blocked = await self.motion_block()
        if blocked is not None:
            return blocked

        try:
            from action_msgs.msg import GoalStatus
            from nav2_msgs.action import NavigateToPose as Nav2Goal
            from rclpy.action import ActionClient
        except ImportError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "nav2_msgs não disponível",
            })

        client = ActionClient(svc._node, Nav2Goal, "/navigate_to_pose")
        if not client.wait_for_server(timeout_sec=5.0):
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "Nav2 não disponível",
            })

        goal = Nav2Goal.Goal()
        goal.pose.header.frame_id = frame_id
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        half = math.radians(yaw_deg) / 2.0
        goal.pose.pose.orientation.z = math.sin(half)
        goal.pose.pose.orientation.w = math.cos(half)

        try:
            goal_handle = await svc._await_future(client.send_goal_async(goal), 5.0)
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "Nav2 não respondeu ao envio do goal em 5s",
            })
        if not goal_handle.accepted:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.PLANNING,
                "error": "Nav2 rejeitou o goal de navegação",
            })

        # send_goal_async só confirma o aceite — o fim da navegação vem de
        # get_result_async, com o status terminal do goal.
        try:
            result = await svc._await_future(goal_handle.get_result_async(), timeout_s)
        except asyncio.TimeoutError:
            await svc._await_future(goal_handle.cancel_goal_async(), 5.0)
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": f"Navegação não terminou em {timeout_s}s — goal cancelado",
            })
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.PLANNING,
                "error": f"Nav2 não chegou ao alvo (status {_GOAL_STATUS_NAMES.get(result.status, result.status)})",
            })

        arrived = await self._monitor.status()
        if arrived["verdict"] != "ok":
            return _localization_error(
                f"Localização degradada ao chegar ({arrived['reason']}) — o Nav2 "
                f"reportou SUCCEEDED, mas o robô provavelmente não está em "
                f"({x:.2f}, {y:.2f})", arrived)

        return json.dumps({"status": "ok", "action": "navigate_to_pose",
                           "target": {"x": x, "y": y, "yaw_deg": yaw_deg},
                           "adherence_pct": arrived["adherence_pct"]})


def _localization_error(message: str, status: dict) -> str:
    return json.dumps({
        "status": "error",
        "failure_category": FailureCategory.LOCALIZATION,
        "error": message,
        "adherence_pct": status["adherence_pct"],
    })
