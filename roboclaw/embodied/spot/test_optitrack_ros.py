"""
test_optitrack_ros.py — testes de SpotService.verify_grasp_optitrack() contra
um rclpy/tf2_ros REAIS (não os stubs de test_optitrack.py).

Diferente de test_optitrack.py (que substitui rclpy/tf2_ros em sys.modules
por stubs), este arquivo sobe um nó ROS2 de verdade, um tf2_ros.Buffer +
TransformListener reais, e um TransformBroadcaster publicando
world->gripper e world->object continuamente em /tf (~50Hz) — como uma
ponte OptiTrack real transmitiria. Pega bugs que os stubs não conseguem,
como o comportamento de tf2 com poucas amostras no buffer
(ExtrapolationException ao consultar Time() "latest" com uma única
amostra publicada).

Requer ROS2 instalado e "sourced":
    source /opt/ros/<distro>/setup.bash
    python3 roboclaw/embodied/spot/test_optitrack_ros.py

Se rclpy/tf2_ros não estiverem disponíveis, o script reporta e sai com
código 0 (skip), não falha — mesmo espírito do marker `hardware` dos testes
em tests/ (pytest -m 'not hardware'), mas para este runner manual.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import types

_HERE = __import__("os").path.abspath(__import__("os").path.dirname(__file__))
_ROOT = __import__("os").path.abspath(__import__("os").path.join(_HERE, "../../.."))
if _ROOT not in sys.path: sys.path.insert(0, _ROOT)

try:
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.executors import SingleThreadedExecutor
    from tf2_ros import Buffer, LookupException, TransformBroadcaster, TransformListener
except ImportError as exc:
    print(f"SKIP: ROS2 não disponível neste ambiente ({exc}).")
    print("Rode `source /opt/ros/<distro>/setup.bash` antes deste script.")
    sys.exit(0)

# Stub só da cadeia roboclaw.agent (não tem relação com ROS2, evita precisar
# de pydantic_settings instalado — mesmo truque de test_tools.py).
for _n in ("roboclaw.agent", "roboclaw.agent.tools", "roboclaw.agent.tools.base"):
    _s = types.ModuleType(_n); _s.__path__ = []; sys.modules[_n] = _s
class _Tool:
    pass
sys.modules["roboclaw.agent.tools.base"].Tool = _Tool

from roboclaw.embodied.spot.optitrack import GraspCoMotionVerifier, OptiTrackConfig
from roboclaw.embodied.spot.service import SpotService


class LiveMocapStub:
    """Republica world->gripper e world->object continuamente a ~50Hz, como
    uma ponte OptiTrack real — nunca one-shot, senão tf2 recusa extrapolar
    uma consulta 'latest' contra uma única amostra (ExtrapolationException)."""

    def __init__(self, node, broadcaster, rate_hz: float = 50.0) -> None:
        self._node = node
        self._br = broadcaster
        self._period = 1.0 / rate_hz
        self._lock = threading.Lock()
        self._gripper = (0.0, 0.0, 0.0)
        self._object = (0.0, 0.0, 0.0)
        self._running = False
        self._thread: threading.Thread | None = None

    def set_gripper(self, x: float, y: float, z: float) -> None:
        with self._lock:
            self._gripper = (x, y, z)

    def set_object(self, x: float, y: float, z: float) -> None:
        with self._lock:
            self._object = (x, y, z)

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
                g, o = self._gripper, self._object
            self._publish("world", "gripper", *g)
            self._publish("world", "object", *o)
            _t.sleep(self._period)

    def _publish(self, parent: str, child: str, x: float, y: float, z: float) -> None:
        t = TransformStamped()
        t.header.stamp = self._node.get_clock().now().to_msg()
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = z
        t.transform.rotation.w = 1.0
        self._br.sendTransform(t)


async def main() -> int:
    rclpy.init()
    node = rclpy.create_node("test_optitrack_real_ros_node")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    broadcaster = TransformBroadcaster(node)
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    mocap = LiveMocapStub(node, broadcaster, rate_hz=50.0)
    mocap.set_gripper(0.50, 0.00, 0.30)
    mocap.set_object(0.52, 0.01, 0.28)
    mocap.start()
    await asyncio.sleep(0.5)  # deixa o tf2 acumular amostras suficientes

    cfg = OptiTrackConfig(
        enabled=True, gripper_frame="gripper", object_frame="object",
        position_tolerance_m=0.03, settle_time_s=0.3, lookup_timeout_s=2.0,
    )
    svc = SpotService(optitrack_config=cfg)
    svc._ready = True  # pula _init_ros() (que exigiria grasp_pipeline_interfaces)
    svc._tf_buffer = tf_buffer
    svc._optitrack_verifier = GraspCoMotionVerifier(tf_buffer, cfg)

    failures: list[str] = []

    def check(label: str, cond: bool) -> None:
        print(("✓ " if cond else "✗ ") + label)
        if not cond:
            failures.append(label)

    empty_buffer = Buffer()  # nunca alimentado, só para esta checagem
    raised = False
    try:
        empty_buffer.lookup_transform("gripper", "object", rclpy.time.Time())
    except LookupException:
        raised = True
    check("tf2 lookup_transform real levanta LookupException em buffer vazio", raised)

    before = svc._optitrack_verifier.lookup_relative_translation()
    check(f"lookup_relative_translation() resolve um transform real via tf2 (before={before})",
          before is not None)

    # --- Caso 1: co-movimento real (objeto se move rigidamente com o gripper) ---
    async def _carry_with_comotion(timeout_s: float = 15.0) -> str:
        mocap.set_gripper(0.30, 0.00, 0.50)
        mocap.set_object(0.32, 0.01, 0.48)  # mesmo delta do gripper -> preso rigidamente
        await asyncio.sleep(0.2)
        return json.dumps({"status": "ok", "action": "move_arm_to_carry", "pose": "carry"})

    svc.move_arm_to_carry = _carry_with_comotion
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    check(f"ROS real: co-movimento confirma sucesso do grasp (result={result})",
          data.get("status") == "ok" and data.get("co_motion") is True)

    # --- Caso 2: objeto ficou para trás (sem co-movimento) ---
    mocap.set_gripper(0.50, 0.00, 0.30)
    mocap.set_object(0.52, 0.01, 0.28)
    await asyncio.sleep(0.5)

    async def _carry_without_comotion(timeout_s: float = 15.0) -> str:
        mocap.set_gripper(0.30, 0.00, 0.50)  # objeto não acompanha -> ficou na mesa
        await asyncio.sleep(0.2)
        return json.dumps({"status": "ok", "action": "move_arm_to_carry", "pose": "carry"})

    svc.move_arm_to_carry = _carry_without_comotion
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    check(f"ROS real: objeto ficou para trás -> failure_category=grasp (result={result})",
          data.get("status") == "error" and data.get("failure_category") == "grasp")

    # --- Caso 3: frame nunca publicado em /tf -> erro estruturado, sem crash ---
    cfg2 = OptiTrackConfig(enabled=True, gripper_frame="gripper", object_frame="ghost_object",
                           position_tolerance_m=0.03, settle_time_s=0.1, lookup_timeout_s=0.5)
    svc2 = SpotService(optitrack_config=cfg2)
    svc2._ready = True
    svc2._tf_buffer = tf_buffer
    svc2._optitrack_verifier = GraspCoMotionVerifier(tf_buffer, cfg2)
    svc2.move_arm_to_carry = _carry_with_comotion
    result = await svc2.verify_grasp_optitrack()
    data = json.loads(result)
    check(f"ROS real: frame nunca publicado em /tf -> image_capture, sem crash (result={result})",
          data.get("status") == "error" and data.get("failure_category") == "image_capture")

    mocap.stop()
    executor.shutdown()
    spin_thread.join(timeout=2.0)
    node.destroy_node()
    rclpy.shutdown()

    print()
    print("=" * 62)
    if failures:
        print(f"{len(failures)} check(s) FALHARAM: {failures}")
        return 1
    print(f"Todos os {5} checks passaram (ROS2 real).")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
