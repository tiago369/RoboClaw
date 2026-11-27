"""
gripper_state.py
================
GripperStateMonitor — lê a abertura real do gripper do Spot via
/joint_states (junta `arm_f1x`) para dizer se um close pegou algo.

Sinal físico, independente da câmera: o gripper do Spot fecha até parar —
num objeto, as garras param abertas; no vazio, vão até o fim de curso.
Convenção do driver spot_ros2 (confirmada no robô real, ver
arm_cartesian_bridge.py em spot_moveit_config): arm_f1x ≈ 0.0 rad com o
gripper totalmente fechado e ≈ -1.57 rad totalmente aberto.

/close_gripper (spot_wrapper.gripper_close) só retorna depois de
block_until_gripper_command_completes, então a leitura logo após o close já
é a posição final das garras.

Por que não /manipulation_state (is_gripper_holding_item, do próprio
Boston Dynamics): o tipo bosdyn_api_msgs não existe no container
roboclaw-ros-bridge; sensor_msgs/JointState existe em qualquer ROS2.
"""
from __future__ import annotations

import threading
from typing import Any

_GRIPPER_JOINT = "arm_f1x"

# Abaixo disto (|arm_f1x|, rad) o gripper fechou até o fim de curso — nada
# entre as garras. 0.08 rad ≈ 1 cm de abertura na ponta das garras: objetos
# do banco de testes (caixas/cubos de alguns cm) param bem acima disso.
# CALIBRAR no robô: fechar no vazio e ler arm_f1x (ver `position_rad`).
_EMPTY_CLOSE_MAX_RAD = 0.08
# Acima disto (|arm_f1x|, rad) as garras quase não fecharam — travaram abertas
# contra algo maior que o vão útil (ex.: um objeto vizinho na mesa: o cubo
# amarelo de 2026-10-01 parou em -1.45 rad, com o gripper aberto em ~-1.57).
# Objetos pegos de verdade no mesmo dia: cubos de 6.5 cm -0.52 a -0.75 rad.
_STALLED_OPEN_MIN_RAD = 1.35


class GripperStateMonitor:
    """Assina /joint_states e guarda a última posição de arm_f1x."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._position_rad: float | None = None

    def attach(self, node: Any) -> None:
        from sensor_msgs.msg import JointState
        node.create_subscription(JointState, "/joint_states", self._joint_states_cb, 10)

    def _joint_states_cb(self, msg: Any) -> None:
        if _GRIPPER_JOINT not in msg.name:
            return
        with self._lock:
            self._position_rad = msg.position[msg.name.index(_GRIPPER_JOINT)]

    def holding_check(self) -> dict:
        """{gripper_position_rad, holding_object}; holding_object é None se
        /joint_states ainda não publicou arm_f1x (sem conclusão possível)."""
        with self._lock:
            position = self._position_rad
        if position is None:
            return {"gripper_position_rad": None, "holding_object": None, "gripper_state": None}
        if abs(position) <= _EMPTY_CLOSE_MAX_RAD:
            state = "closed_empty"
        elif abs(position) >= _STALLED_OPEN_MIN_RAD:
            state = "stalled_open"
        else:
            state = "holding"
        return {
            "gripper_position_rad": round(position, 4),
            "holding_object": state == "holding",
            "gripper_state": state,
        }
