"""
relocalizer.py
===============
Relocalizer — recupera a localização do robô no mapa (AMCL do Nav2).

O AMCL roda congelado (update_min_d/a = 1000 no nav2_params.yaml: as
correções contínuas brigavam com a odometria ICP/EKF). Congelado, ele ainda
integra um scan quando forçado — por /initialpose ou /request_nomotion_update
— e é isso que os métodos abaixo exploram. Parâmetros do teste a seco no
Spot real (2026-09-25):

  local     duas etapas, sem mover o robô: /initialpose na estimativa atual
            com desvio largo (1,25 m, 45°) + 20 nomotion_update a cada 0,7 s;
            depois /initialpose na nova estimativa com desvio fino (0,3 m,
            15°) + 10 nomotion_update. Recupera até ~1,3 m e 30° em ~35 s.
  global    /reinitialize_global_localization + giro de 360° no lugar
            (0,35 rad/s por 18 s, nomotion_update a cada 0,7 s), fechando
            com a etapa fina do local. Recuperou ~3 m. Sem o giro, converge
            para o lugar errado.
  from_pose /initialpose numa pose conhecida (ex.: lugar salvo, com evidência
            externa de que o robô está lá) + a etapa fina.

Depois de qualquer método, a aderência do laser ao mapa é medida de novo
(LocalizationMonitor) e só conta como sucesso se o veredito for ok (≥ 60%,
ADHERENCE_OK) — o mesmo critério que libera o movimento da base. Um limite
mais alto (75%, do teste a seco perto da origem) reprovava lugares bem
localizados: no hallway a aderência de referência é ~66% (2026-09-25).
"""
from __future__ import annotations

import asyncio
import math
import time
from typing import Any

_NOMOTION_PERIOD_S = 0.7
_WIDE_STAGE = (1.25, 45.0, 20)   # (desvio xy m, desvio yaw graus, nº de nomotion_update)
_FINE_STAGE = (0.3, 15.0, 10)
_GLOBAL_SPIN_RAD_S = 0.35
_GLOBAL_SPIN_S = 18.0            # ~360°
_SERVICE_WAIT_S = 5.0
_PUBLISHER_DISCOVERY_S = 1.5

METHODS = ("auto", "local", "global", "from_pose")


class Relocalizer:
    """Colabora com SpotService (nó, _cmd_vel_pub, get_current_pose,
    _await_future) e com um LocalizationMonitor para verificar o resultado."""

    def __init__(self, service: Any, monitor: Any) -> None:
        self._svc = service
        self._monitor = monitor
        self._initialpose_pub: Any = None
        self._nomotion_client: Any = None
        self._global_client: Any = None

    async def relocalize(self, method: str = "auto", x: float | None = None,
                         y: float | None = None, yaw_deg: float | None = None) -> dict:
        """Executa o método pedido e mede o resultado.

        auto: local; se o veredito não ficar ok, global.
        Retorna {"status": "ok"|"error", "attempts": [{method, adherence_pct}],
        "localization": <último status do monitor>, "error"?}.
        """
        if method not in METHODS:
            raise ValueError(f"método de relocalização desconhecido: {method}")
        if method == "from_pose" and None in (x, y, yaw_deg):
            raise ValueError("from_pose requer x, y e yaw_deg")
        await self._ensure_ros()

        plan = {"auto": ("local", "global"), "local": ("local",),
                "global": ("global",), "from_pose": ("from_pose",)}[method]
        attempts: list[dict] = []
        for step in plan:
            if step == "local":
                await self._local()
            elif step == "global":
                await self._global()
            else:
                await self._stage(x, y, yaw_deg, *_FINE_STAGE)
            status = await self._monitor.status()
            attempts.append({"method": step, "adherence_pct": status["adherence_pct"]})
            if status["verdict"] == "ok":
                return {"status": "ok", "attempts": attempts, "localization": status}

        tried = ", ".join(f"{a['method']}: {_pct(a['adherence_pct'])}" for a in attempts)
        return {
            "status": "error", "attempts": attempts, "localization": status,
            "error": (f"Relocalização falhou — aderência do laser ao mapa não chegou a "
                      f"{100 * self._monitor.adherence_ok:.0f}% ({tried})"),
        }

    async def _local(self) -> None:
        for std_xy, std_yaw, n in (_WIDE_STAGE, _FINE_STAGE):
            pose = await self._current_pose()
            await self._stage(pose["x"], pose["y"], pose["yaw_deg"], std_xy, std_yaw, n)

    async def _global(self) -> None:
        from std_srvs.srv import Empty
        await self._svc._await_future(self._global_client.call_async(Empty.Request()), _SERVICE_WAIT_S)
        await self._spin_with_updates()
        pose = await self._current_pose()
        await self._stage(pose["x"], pose["y"], pose["yaw_deg"], *_FINE_STAGE)

    async def _stage(self, x: float, y: float, yaw_deg: float,
                     std_xy: float, std_yaw_deg: float, n_updates: int) -> None:
        self._publish_initialpose(x, y, yaw_deg, std_xy, std_yaw_deg)
        for _ in range(n_updates):
            await asyncio.sleep(_NOMOTION_PERIOD_S)
            await self._nomotion_update()

    async def _spin_with_updates(self) -> None:
        """Gira ~360° no lugar, forçando um update do AMCL a cada 0,7 s.
        Sempre termina com velocidade zero, mesmo se um update falhar."""
        from geometry_msgs.msg import Twist
        twist = Twist()
        twist.angular.z = _GLOBAL_SPIN_RAD_S
        start = last = time.monotonic()
        try:
            while time.monotonic() - start < _GLOBAL_SPIN_S:
                self._svc._cmd_vel_pub.publish(twist)
                if time.monotonic() - last >= _NOMOTION_PERIOD_S:
                    await self._nomotion_update()
                    last = time.monotonic()
                await asyncio.sleep(0.1)
        finally:
            for _ in range(10):
                self._svc._cmd_vel_pub.publish(Twist())
                await asyncio.sleep(0.05)

    async def _nomotion_update(self) -> None:
        from std_srvs.srv import Empty
        await self._svc._await_future(self._nomotion_client.call_async(Empty.Request()), _SERVICE_WAIT_S)

    def _publish_initialpose(self, x: float, y: float, yaw_deg: float,
                             std_xy: float, std_yaw_deg: float) -> None:
        from geometry_msgs.msg import PoseWithCovarianceStamped
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self._svc._node.get_clock().now().to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(x), float(y)
        half = math.radians(yaw_deg) / 2.0
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(half), math.cos(half)
        msg.pose.covariance[0] = msg.pose.covariance[7] = std_xy ** 2
        msg.pose.covariance[35] = math.radians(std_yaw_deg) ** 2
        self._initialpose_pub.publish(msg)

    async def _current_pose(self) -> dict:
        pose = await self._svc.get_current_pose()
        if pose is None:
            raise RuntimeError("sem TF map → body — o AMCL não está publicando uma estimativa")
        return pose

    async def _ensure_ros(self) -> None:
        if self._initialpose_pub is not None:
            return
        self._svc._ensure_ready()
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from std_srvs.srv import Empty
        node = self._svc._node
        nomotion = node.create_client(Empty, "/request_nomotion_update")
        global_ = node.create_client(Empty, "/reinitialize_global_localization")
        for client, name in ((nomotion, "/request_nomotion_update"),
                             (global_, "/reinitialize_global_localization")):
            if not client.wait_for_service(timeout_sec=_SERVICE_WAIT_S):
                raise RuntimeError(f"serviço {name} do AMCL não disponível")
        self._nomotion_client, self._global_client = nomotion, global_
        pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        await asyncio.sleep(_PUBLISHER_DISCOVERY_S)  # discovery — senão a 1ª mensagem se perde
        self._initialpose_pub = pub


def _pct(value: float | None) -> str:
    return "sem medição" if value is None else f"{value:.0f}%"
