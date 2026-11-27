"""
localization_monitor.py
========================
LocalizationMonitor — mede se o robô está bem localizado no mapa.

Sinal principal: aderência do laser ao mapa — a fração dos pontos do /scan
que caem em (ou a até ~0,10 m de) uma célula ocupada do /map, usando o TF
map → frame do laser. Teste a seco no Spot real (2026-09-25, AMCL congelado
com update_min_d/a = 1000): 77–88% com a pose certa, 12–27% com uma pose
errada de 0,8–1,3 m. A covariância do /amcl_pose NÃO detecta esse erro (uma
pose errada injetada com covariância pequena deixa o AMCL "confiante") — por
isso ela só é reportada como informação, nunca decide o veredito.

A conta é a mesma do script usado no teste a seco (scan_fit.py), para que
o limite medido lá (ok ≥ 60%) valha aqui sem recalibrar. A aderência de
referência varia com o lugar: 77–88% perto da origem, ~66% no hallway.

Colabora com SpotService (nó, tf_buffer, get_current_pose), no mesmo padrão
de ArmPoseController — não possui recursos ROS2 próprios além das suas
assinaturas.
"""
from __future__ import annotations

import asyncio
import math
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from roboclaw.embodied.spot.orientation import quat_to_euler_deg

ADHERENCE_OK = 0.60          # abaixo disso: localização degradada
_OCCUPIED_THRESHOLD = 65     # valor de célula do OccupancyGrid considerado ocupado
_DILATE_CELLS = 2            # ~0,10 m com mapa de 0,05 m/célula
_MAX_RANGE_M = 15.0
_MIN_POINTS = 20             # scan com menos pontos válidos é descartado
_N_SCANS = 5                 # scans novos promediados por medição
_STATUS_TIMEOUT_S = 5.0
_TF_WAIT_S = 0.2             # espera pelo TF do instante do scan


def occupied_mask(grid: np.ndarray, dilate_cells: int = _DILATE_CELLS) -> np.ndarray:
    """Células ocupadas do mapa, dilatadas em `dilate_cells` (vizinhança-4)
    para que ruído pequeno de TF/alcance ainda conte como acerto."""
    occ = grid >= _OCCUPIED_THRESHOLD
    for _ in range(dilate_cells):
        g = occ.copy()
        g[1:, :] |= occ[:-1, :]
        g[:-1, :] |= occ[1:, :]
        g[:, 1:] |= occ[:, :-1]
        g[:, :-1] |= occ[:, 1:]
        occ = g
    return occ


def scan_adherence(
    ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    laser_pose: tuple[float, float, float],
    occ: np.ndarray,
    origin_xy: tuple[float, float],
    resolution: float,
) -> float | None:
    """Fração dos pontos válidos do scan que caem em células ocupadas.

    laser_pose: (x, y, yaw_rad) do frame do laser no frame map.
    Retorna None se o scan tem menos de _MIN_POINTS pontos válidos.
    Pontos fora do mapa contam como não aderentes.
    """
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_increment
    ok = np.isfinite(r) & (r > range_min) & (r < min(range_max, _MAX_RANGE_M))
    r, a = r[ok], a[ok]
    if len(r) < _MIN_POINTS:
        return None
    tx, ty, th = laser_pose
    px = tx + r * np.cos(a + th)
    py = ty + r * np.sin(a + th)
    i = ((px - origin_xy[0]) / resolution).astype(int)
    j = ((py - origin_xy[1]) / resolution).astype(int)
    height, width = occ.shape
    inside = (i >= 0) & (i < width) & (j >= 0) & (j < height)
    hit = np.zeros(len(r), dtype=bool)
    hit[inside] = occ[j[inside], i[inside]]
    return float(hit.mean())


class LocalizationMonitor:
    """Assina /map, /scan e /amcl_pose (sob demanda, na primeira medição) e
    mede a aderência do laser ao mapa."""

    def __init__(self, service: Any, adherence_ok: float = ADHERENCE_OK) -> None:
        self._svc = service
        # Limite do veredito ok (fração). Configurável por spot.localization.adherence_ok_pct
        # no manifest (ros_link/manifest.load_adherence_ok): onde o ambiente mudou desde o
        # mapa, a pose certa fica abaixo de 60% (S5b, 2026-09-28: 37-40% na chegada).
        self.adherence_ok = adherence_ok
        self._lock = threading.Lock()
        self._subscribed = False
        self._occ: np.ndarray | None = None
        self._map_info: Any = None
        self._scans: deque = deque(maxlen=_N_SCANS)
        self._scan_count = 0
        self._amcl: Any = None

    def _ensure_subscribed(self) -> None:
        self._svc._ensure_ready()
        with self._lock:
            if self._subscribed:
                return
            from geometry_msgs.msg import PoseWithCovarianceStamped
            from nav_msgs.msg import OccupancyGrid
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import LaserScan

            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            node = self._svc._node
            node.create_subscription(OccupancyGrid, "/map", self._map_cb, latched)
            node.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
            node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._amcl_cb, latched)
            self._subscribed = True

    def _map_cb(self, msg: Any) -> None:
        grid = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        occ = occupied_mask(grid)
        with self._lock:
            self._occ, self._map_info = occ, msg.info

    def _scan_cb(self, msg: Any) -> None:
        with self._lock:
            self._scans.append(msg)
            self._scan_count += 1

    def _amcl_cb(self, msg: Any) -> None:
        with self._lock:
            self._amcl = msg

    async def status(self) -> dict:
        """Mede a aderência sobre _N_SCANS scans recebidos DEPOIS desta
        chamada (não scans antigos, de antes de uma relocalização).

        Retorna {"verdict": "ok"|"degraded", "adherence_pct", "n_scans",
        "pose", "amcl_std", "reason"} — "degraded" também quando o mapa, o
        scan ou o TF não estão disponíveis (sem medição não há como afirmar
        que o robô está localizado).
        """
        self._ensure_subscribed()
        with self._lock:
            start = self._scan_count
        deadline = time.monotonic() + _STATUS_TIMEOUT_S
        while time.monotonic() < deadline:
            with self._lock:
                fresh = self._scan_count - start
            if fresh >= _N_SCANS and self._occ is not None:
                break
            await asyncio.sleep(0.1)

        with self._lock:
            fresh = min(self._scan_count - start, _N_SCANS)
            scans = list(self._scans)[-fresh:] if fresh > 0 else []
            occ, info, amcl = self._occ, self._map_info, self._amcl

        base = {"pose": await self._svc.get_current_pose(), "amcl_std": _amcl_std(amcl)}
        if occ is None:
            return {**base, "verdict": "degraded", "adherence_pct": None, "n_scans": 0,
                    "reason": f"/map não recebido em {_STATUS_TIMEOUT_S:.0f}s"}
        if not scans:
            return {**base, "verdict": "degraded", "adherence_pct": None, "n_scans": 0,
                    "reason": f"nenhum /scan novo em {_STATUS_TIMEOUT_S:.0f}s"}

        fits = [f for f in (self._adherence(s, occ, info) for s in scans) if f is not None]
        if not fits:
            return {**base, "verdict": "degraded", "adherence_pct": None, "n_scans": 0,
                    "reason": "sem TF map → laser ou scans sem pontos válidos"}
        pct = round(100 * float(np.mean(fits)), 1)
        verdict = "ok" if pct >= 100 * self.adherence_ok else "degraded"
        reason = "" if verdict == "ok" else (
            f"aderência do laser ao mapa {pct:.0f}% < {100 * self.adherence_ok:.0f}%")
        return {**base, "verdict": verdict, "adherence_pct": pct,
                "n_scans": len(fits), "reason": reason}

    def _adherence(self, scan: Any, occ: np.ndarray, info: Any) -> float | None:
        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import ConnectivityException, ExtrapolationException, LookupException

        # TF no instante do scan, não o mais recente: logo depois de o Nav2
        # parar o corpo ainda se acomoda, e projetar o scan com a pose de outro
        # instante derrubava a aderência (hallway, 2026-09-25: 59% na chegada,
        # 69,5% parado segundos depois, mesma posição). Scan sem TF para o seu
        # instante é descartado.
        try:
            t = self._svc._tf_buffer.lookup_transform(
                "map", scan.header.frame_id, Time.from_msg(scan.header.stamp),
                timeout=Duration(seconds=_TF_WAIT_S))
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None
        q = t.transform.rotation
        _, _, yaw_deg = quat_to_euler_deg(q.x, q.y, q.z, q.w)
        laser_pose = (t.transform.translation.x, t.transform.translation.y, math.radians(yaw_deg))
        return scan_adherence(
            np.array(scan.ranges), scan.angle_min, scan.angle_increment,
            scan.range_min, scan.range_max, laser_pose, occ,
            (info.origin.position.x, info.origin.position.y), info.resolution,
        )


def _amcl_std(msg: Any) -> dict | None:
    if msg is None:
        return None
    c = msg.pose.covariance
    return {"x_m": round(math.sqrt(c[0]), 3), "y_m": round(math.sqrt(c[7]), 3),
            "yaw_deg": round(math.degrees(math.sqrt(c[35])), 1)}
