"""
surface_place.py
================
SurfacePlacer — solta o objeto segurado sobre uma superfície (mesa ou chão)
em frente ao robô, depois de uma navegação (S7: "carry it to the hallway and
put it down on the floor", "bring it to the workbench and put it on the
table"). pick_and_place não serve aqui: ele empilha sobre um objeto-alvo
segmentado ANTES do pick, com a base parada; neste caso o pick foi em outro
lugar e o alvo é uma superfície, não um objeto.

A câmera da mão não serve para medir a superfície com o objeto na garra: ela
fica na palma, entre os dedos, e o objeto tapa a vista (S7, 2026-10-10). A
superfície vem das câmeras de profundidade frontais do corpo
(/depth_registered/{frontleft,frontright}/image), que veem a mesa à frente.

Fluxo (com o objeto na garra):
  1. braço à home (move_to_home mantém o gripper fechado quando segura algo;
     segurando, o punho pode parar em pitch ~70° — aceito se a mão estiver na
     posição da home olhando para baixo);
  2. superfície no corredor à frente da mão, nas câmeras frontais:
     - chão: mediana dos pontos em volta do ponto sob a mão;
     - mesa: o nível horizontal mais populoso acima do chão; a borda da mesa
       (x mínimo desse nível) define até onde a mão estende: _EDGE_MARGIN_M
       além da borda, no máximo _MAX_REACH_X_M;
     pontos acima da superfície em volta do ponto de soltura = ocupado;
  3. desce rápido até
         z_mão = z_superfície + pendurado + folga + _APPROACH_M
     e depois estende a mão (dx) sobre a mesa (alta, a mão não alcança além da borda)
     onde "pendurado" = z_mão no grasp − base do objeto (z mínimo da nuvem
     segmentada), guardado por SpotService.execute_grasp;
  4. desce em passos de _STEP_M até a força na mão (/status/end_effector_force)
     subir _CONTACT_N acima da linha de base (o objeto tocou a superfície), ou
     até _OVERSHOOT_M abaixo da altura estimada;
  5. abre o gripper, sobe _RETREAT_M e volta à home.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

from roboclaw.embodied.spot.failures import FailureCategory

_FRONT_CAMS = ("frontleft", "frontright")
_FRONT_MAX_AGE_S = 2.0
_FRONT_WAIT_S = 3.0
_MIN_DEPTH_M = 0.15
_MAX_DEPTH_M = 3.00
_CORRIDOR_HALF_WIDTH_M = 0.25  # |y - y_mão| considerado ao procurar a mesa
_CORRIDOR_X_M = (0.30, 1.60)
_TABLE_MIN_RISE_M = 0.15       # mesa = nível pelo menos isto acima do chão
_LEVEL_BAND_M = 0.02
_TABLE_MIN_EXTENT_M = 0.10
_ARM_RADIUS_M = 0.10          # em volta da mão: o braço/objeto segurado, não a mesa
_FACE_DEPTH_M = 0.08          # faixa a partir da borda usada para a altura da mesa
_EDGE_MARGIN_M = 0.15          # mão este tanto além da borda da mesa
_MAX_REACH_X_M = 1.00          # x máximo da mão (body) ao estender
_PLACE_RADIUS_M = 0.08         # raio do lugar de soltura
_OCCUPIED_RISE_M = 0.03        # pontos nesse raio acima da superfície + isto = ocupado ...
_OCCUPIED_TOP_M = 0.20         # ... até isto acima (mais alto = o próprio braço/objeto na vista)
_OCCUPIED_FRACTION = 0.10
_MIN_POINTS = 30
_DEFAULT_HANG_M = 0.10         # sem registro do grasp: mão ~10 cm acima da base do objeto
_MAX_DESCENT_M = 1.10
_APPROACH_M = 0.05             # descida rápida para até isto acima da altura estimada
_STEP_M = 0.01
_OVERSHOOT_M = 0.06            # passos até isto abaixo da altura estimada, se não houver contato
_CONTACT_N = 5.0
_FORCE_SETTLE_S = 0.3
_RETREAT_M = 0.15
_SURFACES = ("table", "floor")
_HOME_XYZ = (0.703, -0.0002, 0.497)  # ArmPoseController._send_home
_HOME_POS_TOL_M = 0.03
_HOME_MIN_PITCH_DEG = 60.0


def find_surface(pts, surface: str, hand_xy: tuple[float, float], max_z: float) -> dict:
    """Superfície no corredor à frente da mão, de pontos no frame body (N x 3), abaixo de max_z (a base do
    objeto segurado: o braço e o objeto também aparecem nas câmeras frontais).
    {surface_z, place_x, place_y, edge_x?, n, occupied_fraction} ou {"error": ...}."""
    import numpy as np

    hx, hy = hand_xy
    c = pts[(np.abs(pts[:, 1] - hy) <= _CORRIDOR_HALF_WIDTH_M)
            & (pts[:, 0] >= _CORRIDOR_X_M[0]) & (pts[:, 0] <= _CORRIDOR_X_M[1]) & (pts[:, 2] < max_z)]
    if len(c) < _MIN_POINTS:
        return {"error": f"só {len(c)} pontos das câmeras frontais à frente da mão"}
    floor_z = float(np.percentile(c[:, 2], 5))
    out: dict = {"floor_z": round(floor_z, 4)}
    if surface == "floor":
        surface_z, px = floor_z, hx
    else:
        # fora do braço e do objeto segurado, que pendem logo sob a mão e também aparecem nas câmeras
        above = c[(c[:, 2] > floor_z + _TABLE_MIN_RISE_M) & (np.hypot(c[:, 0] - hx, c[:, 1] - hy) > _ARM_RADIUS_M)]
        if len(above) < _MIN_POINTS:
            return {**out, "error": "nenhuma mesa à frente: só chão no corredor das câmeras frontais"}
        # As câmeras frontais ficam mais ou menos na altura do tampo: veem a face da frente da mesa e quase
        # nada do tampo (S7 workbench, 2026-10-10). Borda = frente da face; altura = topo da face, só na faixa
        # junto à borda (objetos mais para dentro do tampo não puxam a altura para cima).
        if np.ptp(above[:, 1]) < _TABLE_MIN_EXTENT_M:
            return {**out, "error": "nenhuma mesa à frente: o que está acima do chão é estreito demais (braço?)"}
        edge_x = float(np.percentile(above[:, 0], 2))
        face = above[(above[:, 0] >= edge_x) & (above[:, 0] <= edge_x + _FACE_DEPTH_M)]
        if len(face) < _MIN_POINTS or np.ptp(face[:, 1]) < _TABLE_MIN_EXTENT_M:
            return {**out, "error": "nenhuma mesa à frente: nada largo acima do chão no corredor das câmeras"}
        surface_z = float(np.percentile(face[:, 2], 98))
        px = min(max(hx, edge_x + _EDGE_MARGIN_M), _MAX_REACH_X_M)
        out["edge_x"] = round(edge_x, 4)
        if px < edge_x + 0.05:
            return {**out, "surface_z": surface_z,
                    "error": f"mesa longe demais: borda em x={edge_x:.2f} m, a mão alcança até x={_MAX_REACH_X_M:.2f} m"}
    spot = c[np.hypot(c[:, 0] - px, c[:, 1] - hy) <= _PLACE_RADIUS_M]
    on = spot[np.abs(spot[:, 2] - surface_z) <= _LEVEL_BAND_M]
    # O tampo quase não aparece nas câmeras frontais: a ocupação só é avaliada se houver pontos dele no lugar;
    # senão fica desconhecida (None) e o contato na descida fina é a proteção.
    occupied = None
    if len(on) >= _MIN_POINTS:
        rise = spot[:, 2] - surface_z
        occupied = float(np.mean((rise > _OCCUPIED_RISE_M) & (rise < _OCCUPIED_TOP_M)))
    elif surface == "floor":
        return {**out, "surface_z": surface_z,
                "error": f"só {len(on)} pontos do chão no lugar de soltura (x={px:.2f}) — fora da vista"}
    return {**out, "surface_z": surface_z, "place_x": px, "place_y": hy, "n": int(len(on)),
            "occupied_fraction": occupied}


class SurfacePlacer:
    """Colabora com SpotService (`service`)."""

    def __init__(self, service: Any) -> None:
        self._svc = service
        self._lock = threading.Lock()
        self._front: dict = {}        # cam -> (Image, CameraInfo|None, t_recv)
        self._force: list = []        # (t_recv, |f|)
        self._subscribed = False

    # ------------------------------------------------------------------ sensores
    def _ensure_subs(self) -> None:
        if self._subscribed:
            return
        from geometry_msgs.msg import Vector3Stamped
        from sensor_msgs.msg import CameraInfo, Image

        node = self._svc._node
        for cam in _FRONT_CAMS:
            node.create_subscription(Image, f"/depth_registered/{cam}/image",
                                     lambda m, c=cam: self._on_depth(c, m), 1)
            node.create_subscription(CameraInfo, f"/depth_registered/{cam}/camera_info",
                                     lambda m, c=cam: self._on_info(c, m), 1)
        node.create_subscription(Vector3Stamped, "/status/end_effector_force", self._on_force, 10)
        self._subscribed = True

    def _on_depth(self, cam, msg) -> None:
        with self._lock:
            prev = self._front.get(cam, (None, None, 0.0))
            self._front[cam] = (msg, prev[1], time.monotonic())

    def _on_info(self, cam, msg) -> None:
        with self._lock:
            prev = self._front.get(cam, (None, None, 0.0))
            self._front[cam] = (prev[0], msg, prev[2])

    def _on_force(self, msg) -> None:
        v = msg.vector
        with self._lock:
            self._force.append((time.monotonic(), (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5))
            del self._force[:-200]

    def _force_now(self, window_s: float = _FORCE_SETTLE_S) -> float | None:
        now = time.monotonic()
        with self._lock:
            recent = [f for t, f in self._force if now - t <= window_s]
        return sum(recent) / len(recent) if recent else None

    def _front_points_body(self):
        """Pontos das câmeras de profundidade frontais no frame body (N x 3), só as frescas."""
        import numpy as np
        from rclpy.time import Time
        from scipy.spatial.transform import Rotation as R

        now, out = time.monotonic(), []
        with self._lock:
            front = dict(self._front)
        for cam, (depth, info, t) in front.items():
            if depth is None or info is None or now - t > _FRONT_MAX_AGE_S:
                continue
            if depth.encoding in ("16UC1", "mono16"):
                img = np.frombuffer(depth.data, dtype=np.uint16).reshape(depth.height, depth.width) / 1000.0
            elif depth.encoding == "32FC1":
                img = np.frombuffer(depth.data, dtype=np.float32).reshape(depth.height, depth.width).astype(np.float64)
            else:
                continue
            fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
            v, u = np.mgrid[0:depth.height:2, 0:depth.width:2]
            z = img[v, u]
            ok = np.isfinite(z) & (z > _MIN_DEPTH_M) & (z < _MAX_DEPTH_M)
            z, u, v = z[ok], u[ok], v[ok]
            pts = np.column_stack([(u - cx) * z / fx, (v - cy) * z / fy, z])
            tf = self._svc._tf_buffer.lookup_transform("body", depth.header.frame_id, Time())
            q, tr = tf.transform.rotation, tf.transform.translation
            out.append(R.from_quat([q.x, q.y, q.z, q.w]).apply(pts) + [tr.x, tr.y, tr.z])
        if not out:
            return None, "profundidade das câmeras frontais indisponível"
        return np.vstack(out), None

    async def _wait_front(self):
        deadline = time.monotonic() + _FRONT_WAIT_S
        while True:
            pts, err = self._front_points_body()
            if pts is not None or time.monotonic() > deadline:
                return pts, err
            await asyncio.sleep(0.2)

    # ------------------------------------------------------------------ place
    async def place(self, surface: str, clearance_m: float, timeout_s: float) -> str:
        svc = self._svc

        def fail(category, error, **extra) -> str:
            return json.dumps({"status": "error", "action": "place_on_surface", "surface": surface,
                               "failure_category": category, "error": error, **extra})

        if surface not in _SURFACES:
            return fail(FailureCategory.PLACE, f"surface deve ser um de {_SURFACES}, não '{surface}'")
        holding = svc._gripper_state.holding_check()["holding_object"]
        for _ in range(20):  # logo depois de o bridge subir, /joint_states ainda não chegou (None)
            if holding is not None:
                break
            await asyncio.sleep(0.1)
            holding = svc._gripper_state.holding_check()["holding_object"]
        if holding is not True:
            return fail(FailureCategory.PLACE, "o gripper não está segurando nada — não há o que colocar")
        self._ensure_subs()

        home = json.loads(await svc.move_to_home(timeout_s))
        hand = await svc._arm_pose.get_pose()
        if hand is None:
            return fail(FailureCategory.TIMEOUT, "pose do braço indisponível (TF body->hand)")
        # Segurando um objeto, o punho para em pitch ~70° em vez dos ~89° da home (S7, 2026-10-10) e o
        # grasping_service reporta falha pela orientação; os passos seguintes mantêm a orientação atual.
        if home.get("status") != "ok":
            off = ((hand["x"] - _HOME_XYZ[0]) ** 2 + (hand["y"] - _HOME_XYZ[1]) ** 2
                   + (hand["z"] - _HOME_XYZ[2]) ** 2) ** 0.5
            if off > _HOME_POS_TOL_M or hand["pitch_deg"] < _HOME_MIN_PITCH_DEG:
                return fail(FailureCategory.PLANNING, f"braço não foi à home antes do place: {home.get('error')}")

        pts, err = await self._wait_front()
        if pts is None:
            return fail(FailureCategory.SEGMENTATION, f"não consegui medir a superfície: {err}")
        hang = getattr(svc, "_held_hang_m", None)
        hang_src = "grasp"
        if hang is None or not (0.0 < hang < 0.40):
            hang, hang_src = _DEFAULT_HANG_M, "default"
        m = find_surface(pts, surface, (hand["x"], hand["y"]), hand["z"] - hang - 0.02)
        if "error" in m:
            return fail(FailureCategory.SEGMENTATION, f"não consegui medir a superfície: {m.pop('error')}", **m)
        if m["occupied_fraction"] is not None and m["occupied_fraction"] > _OCCUPIED_FRACTION:
            return fail(FailureCategory.PLACE,
                        f"o lugar de soltura está ocupado ({100 * m['occupied_fraction']:.0f}% dos pontos acima "
                        f"da {surface}) — não soltei o objeto", **m)

        target_z = m["surface_z"] + hang + clearance_m
        reach = m["place_x"] - hand["x"]
        info = {"surface_z": round(m["surface_z"], 4), "surface_source": "front_depth",
                "edge_x": m.get("edge_x"), "reach_m": round(reach, 4), "hand_z_before": round(hand["z"], 4),
                "hang_m": round(hang, 4), "hang_source": hang_src, "clearance_m": clearance_m,
                "target_hand_z": round(target_z, 4), "n_points": m["n"],
                "occupied_fraction": m["occupied_fraction"]}
        descent = hand["z"] - (target_z + _APPROACH_M)
        if not (-_APPROACH_M <= descent <= _MAX_DESCENT_M):
            return fail(FailureCategory.PLANNING,
                        f"descida de {descent:.2f} m fora do intervalo [0, {_MAX_DESCENT_M}] m", **info)

        # Desce antes de estender: com a mão alta o braço não alcança além da borda (S7, 2026-10-10: parou em
        # x=0.93 a z=0.43); na altura de aproximação o objeto passa _APPROACH_M + folga acima do tampo.
        if descent > 0.0:
            down = json.loads(await svc.arm_move_cartesian(dz=-descent, timeout_s=timeout_s))
            if down.get("status") != "ok":
                return fail(FailureCategory.PLANNING, f"descida até a {surface} falhou: {down.get('error')}", **info)
        if reach > 0.01:
            out = json.loads(await svc.arm_move_cartesian(dx=reach, timeout_s=timeout_s))
            if out.get("status") != "ok":
                return fail(FailureCategory.PLANNING, f"não estendi a mão sobre a {surface}: {out.get('error')}", **info)

        # Descida fina: passos curtos até o contato (força na mão) ou até _OVERSHOOT_M abaixo do estimado.
        await asyncio.sleep(_FORCE_SETTLE_S)
        base = self._force_now()
        z, steps, contact, force = target_z + _APPROACH_M, 0, False, None
        while z - _STEP_M >= target_z - _OVERSHOOT_M:
            step = json.loads(await svc.arm_move_cartesian(dz=-_STEP_M, timeout_s=timeout_s))
            steps += 1
            z -= _STEP_M
            await asyncio.sleep(_FORCE_SETTLE_S)
            force = self._force_now()
            if base is not None and force is not None and force - base > _CONTACT_N:
                contact = True
                break
            if step.get("status") != "ok":
                # o comando não chegou ao alvo: algo embaixo segurou a mão (contato sem força medida)
                contact = base is None
                break
        info.update({"fine_steps": steps, "contact": contact, "force_base_n": base and round(base, 2),
                     "force_end_n": force and round(force, 2)})

        opened = json.loads(await svc.open_gripper())
        if opened.get("status") != "ok":
            return fail(FailureCategory.PLACE, f"não abriu o gripper: {opened.get('error')}", **info)
        svc._held_hang_m = None
        up = json.loads(await svc.arm_move_cartesian(dz=_RETREAT_M, timeout_s=timeout_s))
        back = json.loads(await svc.move_to_home(timeout_s))
        return json.dumps({
            "status": "ok", "action": "place_on_surface", "surface": surface, **info,
            "retreat": up.get("status"), "home_after": back.get("status"),
        })
