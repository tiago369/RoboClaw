"""
orientation.py
===============
Conversões entre quaternion (geometry_msgs/Quaternion) e ângulos de Euler
roll/pitch/yaw, e composição de rotações.

Convenção: extrinsic XYZ (roll ao redor de X, pitch ao redor de Y, yaw ao
redor de Z) — a mesma usada por tf2/ROS (REP 103). Usado por
SpotService.get_arm_pose/arm_go_to_pose/arm_rotate_ee para ler e comandar a
orientação do end-effector sem expor quaternions crus nas tools do agente.
"""
from __future__ import annotations

import math


def quat_to_euler_deg(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Quaternion (x, y, z, w) -> (roll_deg, pitch_deg, yaw_deg)."""
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def euler_deg_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """(roll_deg, pitch_deg, yaw_deg) -> quaternion (x, y, z, w)."""
    roll, pitch, yaw = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return x, y, z, w


def quat_multiply(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Produto de Hamilton q1 ⊗ q2 — compõe q2 no referencial local de q1.

    Usado para girar o end-effector relativo à sua própria orientação atual
    (arm_rotate_ee): q_new = q_current ⊗ q_delta.
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )
