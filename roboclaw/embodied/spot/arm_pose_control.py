"""
arm_pose_control.py
====================
ArmPoseController — leitura e comando de pose do end-effector do Spot.

Extraído de SpotService (service.py) para manter o arquivo abaixo do limite
de 1000 linhas do projeto: toda a lógica de pose do braço (ler via TF, mover
para pose absoluta/relativa, girar o end-effector, poses especiais de
observação/carry) vive aqui. SpotService continua dono dos recursos ROS2
compartilhados (nó, executor, grasping_client, tf_buffer) e só delega para
um ArmPoseController — por isso os métodos daqui leem/chamam atributos e
helpers "privados" de `service` (mesmo padrão de colaboração interna que
optitrack.GraspCoMotionVerifier já usa com o tf_buffer de SpotService).
"""
from __future__ import annotations

import asyncio
import json
import math
from typing import Any

from roboclaw.embodied.spot.failures import FailureCategory
from roboclaw.embodied.spot.orientation import euler_deg_to_quat, quat_multiply, quat_to_euler_deg

# Frames usados por get_pose() para ler a pose atual do end-effector via TF —
# 'body' é o mesmo frame já hardcoded nas poses home/observe/carry, 'hand' é
# o frame do end-effector no bridge ROS2 do Spot (mesmo default do parâmetro
# arm_ee_frame em grasp_action_client.py).
_ARM_BASE_FRAME = "body"
_ARM_EE_FRAME = "hand"

# Posições do hand (frame body) em que a base pode andar sem mover o braço:
# recolhido (stow do driver, medido no robô em 2026-10-02) e a pose de carry
# (move_to_carry). Fora delas o braço está estendido e vai para o carry antes.
_STOW_POSITION = (0.554, 0.0, 0.261)
# (0.4, 0, 0.3) até 2026-10-02: com a garra nivelada o braço do Spot não chega
# tão perto do corpo -- parou em (0.570, 0.0, 0.320), 17 cm do alvo, e o
# grasping_service esperou os 30 s e devolveu falha (S3 trial 117). Este é o
# ponto que ele alcança: logo acima do stow, garra para frente.
_CARRY_POSITION = (0.57, 0.0, 0.32)
_SAFE_POSE_TOLERANCE_M = 0.04


class ArmPoseController:
    """Controla e lê a pose do end-effector via grasping_service/TF.

    Colabora com uma instância de SpotService (`service`) para os recursos
    ROS2 compartilhados (_ensure_ready, _ensure_grasp_clients, _grasping_client,
    _tf_buffer, _await_future) e o último estado de gripper comandado
    (_last_gripper_position) — não possui nenhum desses recursos por si só.
    """

    def __init__(self, service: Any) -> None:
        self._svc = service

    async def get_pose(self) -> dict | None:
        """
        Lê a pose atual do end-effector (frame 'hand') relativa ao frame
        'body' via TF. Retorna None se a transform ainda não estiver
        disponível (TF não publicando ou lookup falhou) — não é um erro, é
        "pose desconhecida agora", mesmo padrão de SpotService.get_current_pose
        (base, via TF map → body).

        Usado por move_cartesian/rotate_ee para calcular a pose alvo a partir
        da atual, e pelo spot_arm tool para reportar/memorizar a posição do
        braço (get_arm_pose/save_arm_pose).
        """
        self._svc._ensure_ready()
        from rclpy.time import Time
        from tf2_ros import ConnectivityException, ExtrapolationException, LookupException

        try:
            transform = self._svc._tf_buffer.lookup_transform(_ARM_BASE_FRAME, _ARM_EE_FRAME, Time())
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None

        t = transform.transform.translation
        q = transform.transform.rotation
        roll_deg, pitch_deg, yaw_deg = quat_to_euler_deg(q.x, q.y, q.z, q.w)
        return {
            "frame_id": _ARM_BASE_FRAME,
            "x": round(t.x, 4), "y": round(t.y, 4), "z": round(t.z, 4),
            "roll_deg": round(roll_deg, 1), "pitch_deg": round(pitch_deg, 1), "yaw_deg": round(yaw_deg, 1),
            "orientation": {"x": round(q.x, 4), "y": round(q.y, 4), "z": round(q.z, 4), "w": round(q.w, 4)},
        }

    async def go_to_pose(
        self,
        x: float,
        y: float,
        z: float,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        frame_id: str = "body",
        timeout_s: float = 35.0,
    ) -> str:
        """Move o end-effector para uma pose absoluta (frame `frame_id`,
        default 'body'), preservando o gripper no último estado comandado.
        Referenciado por spot.eap.reset_sequence em spot_manifest.json."""
        orientation = euler_deg_to_quat(roll_deg, pitch_deg, yaw_deg)
        return await self._send_pose((x, y, z), orientation, timeout_s, "arm_go_to_pose", frame_id)

    async def move_cartesian(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        timeout_s: float = 35.0,
    ) -> str:
        """Desloca o end-effector por (dx, dy, dz) metros no frame 'body',
        relativo à sua pose atual (lida via get_pose) — orientação
        inalterada. Base de move_arm_forward/backward/left/right/up/down
        no spot_arm tool."""
        pose = await self.get_pose()
        if pose is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "Pose atual do braço indisponível (TF 'body'->'hand' não publicando).",
            })
        position = (pose["x"] + dx, pose["y"] + dy, pose["z"] + dz)
        orientation = (pose["orientation"]["x"], pose["orientation"]["y"],
                       pose["orientation"]["z"], pose["orientation"]["w"])
        return await self._send_pose(position, orientation, timeout_s, "arm_move_cartesian")

    async def rotate_ee(
        self,
        droll_deg: float = 0.0,
        dpitch_deg: float = 0.0,
        dyaw_deg: float = 0.0,
        timeout_s: float = 35.0,
    ) -> str:
        """Gira o end-effector por (droll_deg, dpitch_deg, dyaw_deg) no seu
        próprio referencial local (composição de quaternion relativa à
        orientação atual, lida via get_pose) — posição inalterada.
        Base de rotate_ee_roll/pitch/yaw no spot_arm tool."""
        pose = await self.get_pose()
        if pose is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "Pose atual do braço indisponível (TF 'body'->'hand' não publicando).",
            })
        q_current = (pose["orientation"]["x"], pose["orientation"]["y"],
                     pose["orientation"]["z"], pose["orientation"]["w"])
        q_delta = euler_deg_to_quat(droll_deg, dpitch_deg, dyaw_deg)
        q_new = quat_multiply(q_current, q_delta)
        position = (pose["x"], pose["y"], pose["z"])
        return await self._send_pose(position, q_new, timeout_s, "arm_rotate_ee")

    async def move_to_observe(self, surface: str = "table", timeout_s: float = 35.0) -> str:
        """
        Move o braço para a pose de observação — posição elevada que
        maximiza o campo de visão da câmera hand antes da segmentação.
        Pose calibrada para o Spot: braço esticado para frente e ligeiramente
        para cima, câmera apontando para a superfície de trabalho.

        `surface='floor'` soma +30° de pitch ao default (chão exige olhar
        mais para baixo do que uma mesa) — só usado quando não há pose
        'observe_floor' salva (ver ArmPoseActions._go_to_observe).
        """
        import math
        pitch_deg = 30.0 + (30.0 if surface == "floor" else 0.0)
        pitch = math.radians(pitch_deg)
        position = (0.7, 0.0, 0.2)
        orientation = (0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2))
        return await self._send_pose(
            position, orientation, timeout_s, "move_arm_to_observe", gripper_position=1.0)

    async def move_to_home(self, timeout_s: float = 35.0) -> str:
        """Move o braço para a home — baixa, câmera da mão apontada para a
        mesa (pose "test_arm" salva pelo usuário; z 0.199 -> 0.497 em
        2026-10-01: de 0.199 a câmera cortava os cubos das pontas).

        Abre o gripper, exceto se ele estiver segurando algo (leitura de
        arm_f1x): abrir na home soltava o objeto de ~50 cm de altura
        (S3, 2026-10-01) — com navegação + manipulação o agente volta à home
        com o objeto na mão antes de andar."""
        holding = self._svc._gripper_state.holding_check()["holding_object"] is True
        result = await self._send_home(holding, timeout_s)
        if json.loads(result)["status"] == "ok":
            return result
        # Saindo da pose de carry, o braço chegou à posição da home com o punho
        # a ~70° em vez de ~89° e ficou preso ali, tentativa após tentativa
        # (S3, 2026-10-02): a configuração de juntas não alcançava a orientação.
        # Uma postura fixa de juntas do driver zera o punho; daí a home de novo.
        reset = json.loads(await self._svc.reset_arm_posture(holding))
        if reset["status"] != "ok":
            return result
        return await self._send_home(holding, timeout_s)

    async def _send_home(self, holding: bool, timeout_s: float) -> str:
        return await self._send_pose(
            (0.703, -0.0002, 0.497), euler_deg_to_quat(117.4, 88.8, 117.4), timeout_s,
            "move_to_home", gripper_position=0.0 if holding else 1.0)

    async def move_to_carry(self, timeout_s: float = 35.0) -> str:
        """
        Move o braço para a pose de carry — posição compacta e segura
        para transportar o objeto durante a navegação sem colidir com
        obstáculos ou desestabilizar o Spot.
        """
        position = _CARRY_POSITION
        orientation = (0.0, 0.0, 0.0, 1.0)
        return await self._send_pose(
            position, orientation, timeout_s, "move_arm_to_carry", gripper_position=0.0)

    async def carry_for_base_motion(self, timeout_s: float = 35.0) -> str | None:
        """Leva o braço à pose de carry antes de a base andar, se o hand não
        estiver recolhido nem já em carry: estendido à frente (home/observe/
        grasp em x ~0.7 m), o braço e o objeto batem em obstáculos que o Nav2
        não vê. Decide pela pose lida via TF, não por um registro dos comandos
        enviados -- o bridge reinicia com o braço onde ele estiver (na home,
        ao fim de cada trial do S3). None = pode andar; senão a resposta JSON
        de erro (pose desconhecida ou carry falhou: a base não anda)."""
        pose = await self.get_pose()
        if pose is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "Movimento da base recusado: pose do braço desconhecida "
                         "(TF 'body'->'hand' não publicando).",
            })
        hand = (pose["x"], pose["y"], pose["z"])
        if any(math.dist(hand, safe) <= _SAFE_POSE_TOLERANCE_M
               for safe in (_STOW_POSITION, _CARRY_POSITION)):
            return None
        result = json.loads(await self.move_to_carry(timeout_s))
        if result["status"] == "ok":
            return None
        return json.dumps({
            "status": "error", "failure_category": FailureCategory.PLANNING,
            "error": (
                "Movimento da base recusado: o braço estava estendido e não foi "
                f"possível levá-lo à pose de carry ({result.get('error')})."
            ),
        })

    async def _send_pose(
        self,
        position: tuple[float, float, float],
        orientation_xyzw: tuple[float, float, float, float],
        timeout_s: float,
        action: str,
        frame_id: str = _ARM_BASE_FRAME,
        gripper_position: float | None = None,
    ) -> str:
        """Publica uma pose alvo em grasping_service. `gripper_position` fixa
        o gripper num valor explícito (poses especiais home/observe/carry);
        None preserva o último estado comandado (_last_gripper_position) —
        usado pelos deslocamentos/rotações relativas, que só devem mover o
        braço, não mexer no gripper. grasping_service exige um GripperCommand
        em toda chamada, então algo precisa ser reenviado de qualquer forma."""
        svc = self._svc
        svc._ensure_ready()
        svc._ensure_grasp_clients()

        if not svc._grasping_client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "grasping_service indisponível",
            })

        from control_msgs.msg import GripperCommand
        from geometry_msgs.msg import PoseStamped
        from grasp_pipeline_interfaces.srv import Grasping

        pose = PoseStamped()
        pose.header.frame_id = frame_id
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = position
        (pose.pose.orientation.x, pose.pose.orientation.y,
         pose.pose.orientation.z, pose.pose.orientation.w) = orientation_xyzw

        if gripper_position is not None:
            svc._last_gripper_position = gripper_position

        req = Grasping.Request()
        req.arm_command = pose
        g_cmd = GripperCommand()
        g_cmd.position = svc._last_gripper_position
        g_cmd.max_effort = 10.0
        req.gripper_command = g_cmd

        try:
            future = svc._grasping_client.call_async(req)
            res = await svc._await_future(future, timeout_s)
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": f"{action} timed out",
            })

        return json.dumps({
            "status": "ok" if res.success else "error",
            "action": action,
            "position": {"x": round(position[0], 4), "y": round(position[1], 4), "z": round(position[2], 4)},
            **({"failure_category": FailureCategory.PLANNING,
                "error": f"Falha ao executar {action}"} if not res.success else {}),
        })
