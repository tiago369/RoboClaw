"""
test_safety_guard_ros.py — testes de SpotService.get_current_pose() e do
geofence de segurança contra rclpy/nav_msgs/geometry_msgs REAIS (não os
stubs/mocks de test_safety_guard.py).

Mesmo espírito de test_optitrack_ros.py: sobe um nó ROS2 de verdade e um
publisher de /odom (nav_msgs/Odometry) continuamente a ~50Hz, como o driver
real do Spot faria — para testar get_current_pose() (que faz uma leitura
pontual via subscription real) e o geofence em _move_linear/navigate_to_pose
contra o pipeline real de mensagens, não uma reimplementação.

Requer ROS2 instalado e "sourced":
    source /opt/ros/<distro>/setup.bash
    python3 roboclaw/embodied/spot/test_safety_guard_ros.py

Se rclpy/nav_msgs não estiverem disponíveis, reporta e sai com código 0
(skip), mesmo espírito do marker `hardware` dos testes em tests/.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import threading
import types

_HERE = __import__("os").path.abspath(__import__("os").path.dirname(__file__))
_ROOT = __import__("os").path.abspath(__import__("os").path.join(_HERE, "../../.."))
if _ROOT not in sys.path: sys.path.insert(0, _ROOT)

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import SingleThreadedExecutor
except ImportError as exc:
    print(f"SKIP: ROS2 não disponível neste ambiente ({exc}).")
    print("Rode `source /opt/ros/<distro>/setup.bash` antes deste script.")
    sys.exit(0)

for _n in ("roboclaw.agent", "roboclaw.agent.tools", "roboclaw.agent.tools.base"):
    _s = types.ModuleType(_n); _s.__path__ = []; sys.modules[_n] = _s
class _Tool:
    pass
sys.modules["roboclaw.agent.tools.base"].Tool = _Tool

from roboclaw.embodied.spot.safety_guard import SafetyBounds
from roboclaw.embodied.spot.service import SpotService


class LiveOdomStub:
    """Publica nav_msgs/Odometry continuamente em /odom a ~50Hz, como o
    driver real do Spot faria — get_current_pose() faz uma leitura pontual
    via subscription, então precisa de um publisher ativo, não one-shot."""

    def __init__(self, node, rate_hz: float = 50.0) -> None:
        self._pub = node.create_publisher(Odometry, "/odom", 10)
        self._period = 1.0 / rate_hz
        self._lock = threading.Lock()
        self._pose = (0.0, 0.0, 0.0)  # x, y, yaw_deg
        self._running = False
        self._thread: threading.Thread | None = None

    def set_pose(self, x: float, y: float, yaw_deg: float = 0.0) -> None:
        with self._lock:
            self._pose = (x, y, yaw_deg)

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        import time as _t
        while self._running:
            with self._lock:
                x, y, yaw_deg = self._pose
            msg = Odometry()
            msg.pose.pose.position.x = x
            msg.pose.pose.position.y = y
            half = math.radians(yaw_deg) / 2.0
            msg.pose.pose.orientation.z = math.sin(half)
            msg.pose.pose.orientation.w = math.cos(half)
            self._pub.publish(msg)
            _t.sleep(self._period)


async def main() -> int:
    rclpy.init()
    node = rclpy.create_node("test_safety_guard_real_ros_node")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    failures: list[str] = []

    def check(label: str, cond: bool) -> None:
        print(("✓ " if cond else "✗ ") + label)
        if not cond:
            failures.append(label)

    # --- fail-closed: geofence configurado, mas /odom nunca publicado ainda ---
    # Precisa rodar ANTES de iniciar o LiveOdomStub -- /odom é um nome de
    # tópico absoluto, global no grafo ROS2; um segundo nó não isola o
    # tópico de um publisher já ativo, então "nunca publicado" só é
    # verdade enquanto realmente nada publicou nele ainda.
    bounds = SafetyBounds(enabled=True, min_x=-5.0, max_x=5.0, min_y=-5.0, max_y=5.0)
    svc_no_odom = SpotService(safety_bounds=bounds)
    svc_no_odom._ready = True
    svc_no_odom._node = node
    svc_no_odom._cmd_vel_pub = node.create_publisher(Twist, "/cmd_vel", 10)
    result = await svc_no_odom.move_forward(1.0)
    data = json.loads(result)
    check(f"geofence configurado + /odom nunca publicado -> fail-closed, não out_of_bounds (result={result})",
          data.get("status") == "error" and data.get("failure_category") != "out_of_bounds"
          and "não foi possível confirmar" in data.get("error", "").lower())

    odom = LiveOdomStub(node, rate_hz=50.0)
    odom.set_pose(0.0, 0.0, 0.0)
    odom.start()
    await asyncio.sleep(0.3)  # deixa /odom acumular publicações

    # --- get_current_pose() contra um /odom real ---
    svc_plain = SpotService()
    svc_plain._ready = True
    svc_plain._node = node
    pose = await svc_plain.get_current_pose()
    check(f"get_current_pose() lê um pose real via /odom (pose={pose})",
          pose is not None and abs(pose["x"]) < 0.01 and abs(pose["y"]) < 0.01)

    # --- geofence configurado: movimento relativo dentro dos limites ---
    svc = SpotService(safety_bounds=bounds)
    svc._ready = True
    svc._node = node
    svc._cmd_vel_pub = node.create_publisher(Twist, "/cmd_vel", 10)

    odom.set_pose(0.0, 0.0, 0.0)
    await asyncio.sleep(0.2)
    result = await svc.move_forward(1.0)  # projeta (1,0) -- dentro do geofence
    data = json.loads(result)
    check(f"move_forward dentro do geofence publica /cmd_vel de verdade e reporta sucesso (result={result})",
          data.get("status") == "ok")

    # --- geofence configurado: movimento relativo bloqueado ---
    odom.set_pose(4.5, 0.0, 0.0)  # perto da borda (max_x=5.0)
    await asyncio.sleep(0.2)
    result = await svc.move_forward(1.0)  # projeta (5.5, 0) -- fora
    data = json.loads(result)
    check(f"move_forward fora do geofence bloqueado antes do /cmd_vel real (result={result})",
          data.get("status") == "error" and data.get("failure_category") == "out_of_bounds")

    # --- geofence respeita o yaw real publicado em /odom ---
    bounds_y = SafetyBounds(enabled=True, min_x=-10.0, max_x=10.0, min_y=-1.0, max_y=1.0)
    svc_yaw = SpotService(safety_bounds=bounds_y)
    svc_yaw._ready = True
    svc_yaw._node = node
    svc_yaw._cmd_vel_pub = node.create_publisher(Twist, "/cmd_vel", 10)
    odom.set_pose(0.0, 0.0, 90.0)  # virado para +y
    await asyncio.sleep(0.2)
    result = await svc_yaw.move_forward(5.0)  # projeta (0, 5) -- fora do range de y
    data = json.loads(result)
    check(f"move_forward respeita o yaw real do /odom, não só x bruto (result={result})",
          data.get("failure_category") == "out_of_bounds")

    # --- navigate_to_pose: bloqueado antes de qualquer tentativa real de Nav2 ---
    result = await svc.navigate_to_pose(x=999.0, y=0.0)
    data = json.loads(result)
    check(f"navigate_to_pose fora do geofence bloqueado antes do Nav2 real (result={result})",
          data.get("status") == "error" and data.get("failure_category") == "out_of_bounds")

    # --- navigate_to_pose: dentro do geofence, chega até a tentativa real de Nav2 ---
    result = await svc.navigate_to_pose(x=1.0, y=1.0, timeout_s=1.0)
    data = json.loads(result)
    check(f"navigate_to_pose dentro do geofence chega até o ActionClient real do Nav2 (result={result})",
          data.get("failure_category") != "out_of_bounds")

    odom.stop()
    executor.shutdown()
    spin_thread.join(timeout=2.0)
    node.destroy_node()
    rclpy.shutdown()

    total = 7
    print()
    print("=" * 62)
    if failures:
        print(f"{len(failures)} check(s) FALHARAM: {failures}")
        return 1
    print(f"Todos os {total} checks passaram (ROS2 real).")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
