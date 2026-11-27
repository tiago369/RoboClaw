"""
tools.py
========
SpotToolGroup — tools do Spot no padrão Tool/ToolRegistry do roboclaw.

Três grupos baseados no grasp_pipeline real:

  spot_base        — base móvel: linear, rotação, navegação
  spot_arm         — pipeline completo de grasp em 4 fases:
                     segment → grasps → plan → execute
                     + home, open/close gripper
  spot_perception  — câmera: status e leitura de câmera hand

Integração no AgentLoop:
    from roboclaw.embodied.spot.tools import create_spot_tools
    from roboclaw.embodied.spot.service import SpotService
    for tool in create_spot_tools(SpotService(), episode_memory):
        loop.tools.register(tool)
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from roboclaw.embodied.spot.failures import FailureCategory
from roboclaw.embodied.spot.localization_tool import SpotLocalizationTool
from roboclaw.embodied.spot.location_tool import SpotLocationTool  # noqa: F401 (re-export)
from roboclaw.embodied.spot.pick_place import PickAndPlacePipeline
from roboclaw.embodied.spot.spot_tool_base import SpotTool

_BASE_ACTIONS = [
    "move_forward", "move_backward", "move_left", "move_right",
    "rotate_left", "rotate_right", "navigate_to_pose",
]

_ARM_ACTIONS = [
    "segment_object",       # Fase 1 — percepção: Gemini + depth → PointCloud2
    "generate_grasps",      # Fase 2 — Contact GraspNet → PoseArray
    "plan_trajectory",      # Fase 3 — cuRobo → target_pose
    "execute_grasp",        # Fase 4 — executa movimento + fecha gripper
    "full_grasp_pipeline",  # Fases 1-4 encadeadas num único tool call
    "pick_and_place",       # Pega object_name e solta em cima de target_name
    "place_on_surface",     # Solta o objeto segurado sobre a mesa/o chão em frente (depois de navegar)
    "move_to_home",         # Move braço para home e abre gripper (fechado se segurando algo)
    "move_to_observe",      # Move braço para pose de observação (pré-segmentação)
    "move_to_carry",        # Move braço para pose de carry (pós-grasp, durante nav)
    "open_gripper",         # Abre gripper via /open_gripper
    "close_gripper",        # Fecha gripper via /close_gripper
    "move_arm_forward", "move_arm_backward",  # Deslocamento relativo do end-effector (frame body)
    "move_arm_left", "move_arm_right",
    "move_arm_up", "move_arm_down",
    "rotate_ee_roll", "rotate_ee_pitch", "rotate_ee_yaw",  # Rotação relativa do end-effector
    "arm_go_to_pose",        # Move o end-effector para uma pose absoluta (x, y, z, roll/pitch/yaw)
    "get_arm_pose",          # Lê a pose atual do end-effector
    "save_arm_pose",         # Salva a pose atual do braço com um nome, na memória
    "go_to_arm_pose",        # Move o braço para uma pose salva pelo nome
    "list_arm_poses",        # Lista as poses de braço salvas
    "delete_arm_pose",       # Remove uma pose de braço salva
]

_PERCEPTION_ACTIONS = [
    "camera_status",       # Verifica se câmera hand está publicando
    "verify_scene",        # Verificação visual de tarefa: captura frame para o LLM julgar o resultado
    "describe_scene",      # Descrição livre da cena atual, ou resposta a uma pergunta específica (VQA)
]


# ---------------------------------------------------------------------------
# Grupo 1: Base móvel
# ---------------------------------------------------------------------------

class SpotBaseTool(SpotTool):
    """
    Controle da base móvel do Spot.

    Ações:
      move_forward / move_backward / move_left / move_right
        distance_m: float = 1.0

      rotate_left / rotate_right
        angle_deg: float = 90.0

      navigate_to_pose
        x: float, y: float (obrigatórios)
        yaw_deg: float = 0.0
        frame_id: str = "map"
    """

    _valid_actions = _BASE_ACTIONS
    _search_motion_actions = frozenset(_BASE_ACTIONS)

    @property
    def name(self) -> str:
        return "spot_base"

    @property
    def description(self) -> str:
        return (
            "Controla a base móvel do Spot. "
            "Movimentos lineares (forward/backward/left/right), rotação in-place "
            "(rotate_left/rotate_right) e navegação autônoma (navigate_to_pose). "
            "Use navigate_to_pose para deslocamentos longos entre ambientes."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": _BASE_ACTIONS,
                           "description": "Ação de base a executar."},
                "distance_m": {"type": "number", "minimum": 0.01, "maximum": 10.0,
                               "description": "Distância em metros. Default 1.0."},
                "angle_deg": {"type": "number", "minimum": 0.0, "maximum": 360.0,
                              "description": "Ângulo em graus. Default 90."},
                "x": {"type": "number", "description": "X no frame map (metros). Obrigatório para navigate_to_pose."},
                "y": {"type": "number", "description": "Y no frame map (metros). Obrigatório para navigate_to_pose."},
                "yaw_deg": {"type": "number", "description": "Heading no destino em graus. Default 0."},
                "frame_id": {"type": "string", "description": "Frame da navegação. Default 'map'."},
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _execute_action(self, action: str, kwargs: dict) -> str:
        if action == "move_forward":
            result = await self._svc.move_forward(kwargs.get("distance_m", 1.0))
        elif action == "move_backward":
            result = await self._svc.move_backward(kwargs.get("distance_m", 1.0))
        elif action == "move_left":
            result = await self._svc.move_left(kwargs.get("distance_m", 1.0))
        elif action == "move_right":
            result = await self._svc.move_right(kwargs.get("distance_m", 1.0))
        elif action == "rotate_left":
            result = await self._svc.rotate(+abs(kwargs.get("angle_deg", 90.0)))
        elif action == "rotate_right":
            result = await self._svc.rotate(-abs(kwargs.get("angle_deg", 90.0)))
        elif action == "navigate_to_pose":
            if "x" not in kwargs or "y" not in kwargs:
                return "Erro: navigate_to_pose requer x e y."
            result = await self._navigate(
                x=kwargs["x"], y=kwargs["y"],
                yaw_deg=kwargs.get("yaw_deg", 0.0),
                frame_id=kwargs.get("frame_id", "map"),
            )
        else:
            return f"Erro: ação '{action}' não tratada."

        self._store(action, result)

        try:
            data = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return result

        if data.get("status") != "ok":
            return f"Erro ao executar {action}: {data.get('error', 'desconhecido')}"

        if action in ("move_forward", "move_backward", "move_left", "move_right"):
            d = action.replace("move_", "")
            return f"Base movida {d} {data['distance_m']:.2f}m em {data['duration_s']:.1f}s."
        if "rotate" in action:
            return f"Base rotacionada {data['direction']} {abs(data['angle_deg']):.1f}° em {data['duration_s']:.1f}s."
        if action == "navigate_to_pose":
            t = data.get("target", {})
            return (
                f"Navegação completa: destino ({t.get('x', 0):.2f}, {t.get('y', 0):.2f})."
                + self._nav_retry_note(data)
            )
        return result


# ---------------------------------------------------------------------------
# Grupo 2: Braço + Pipeline de Grasp
# ---------------------------------------------------------------------------

class SpotArmTool(SpotTool):
    """
    Controla o braço do Spot e executa o pipeline completo de grasp.

    O pipeline usa os serviços reais do grasp_pipeline_interfaces:

      segment_object   → ThreeDSegmentator (Gemini + depth → PointCloud2)
      generate_grasps  → Contact GraspNet (PointCloud2 → PoseArray)
      plan_trajectory  → cuRobo (PoseArray → PoseStamped válida)
      execute_grasp    → Grasping (PoseStamped → executa no hardware)

      full_grasp_pipeline → executa as 4 fases encadeadas automaticamente

    Controle de gripper:
      open_gripper   → /open_gripper (std_srvs/Trigger)
      close_gripper  → /close_gripper (std_srvs/Trigger)
      move_to_home   → pose home + abre gripper (mantém fechado se segurando algo)

    Posicionamento manual do braço (fora do pipeline de grasp):
      move_arm_forward/backward/left/right/up/down → nudge relativo do
        end-effector no frame body (parâmetro step_m)
      rotate_ee_roll/pitch/yaw → rotação relativa do end-effector no seu
        próprio referencial (parâmetro angle_deg)
      arm_go_to_pose  → pose absoluta explícita (x, y, z, roll/pitch/yaw_deg)
      get_arm_pose    → lê a pose atual do end-effector
      save_arm_pose / go_to_arm_pose / list_arm_poses / delete_arm_pose →
        memoriza e reutiliza poses do braço por nome
    """

    def __init__(
        self,
        spot_service: Any,
        episode_memory: Any = None,
        arm_pose_memory: Any = None,
    ) -> None:
        super().__init__(spot_service, episode_memory)
        from roboclaw.embodied.spot.arm_pose_memory import ArmPoseMemory
        from roboclaw.embodied.spot.arm_pose_tool import ArmPoseActions
        self._pose_actions = ArmPoseActions(self, arm_pose_memory or ArmPoseMemory())

    _valid_actions = _ARM_ACTIONS

    @property
    def name(self) -> str:
        return "spot_arm"

    @property
    def description(self) -> str:
        return (
            "Controla o braço do Spot e executa o pipeline de grasp autônomo. "
            "Para pegar um objeto: use full_grasp_pipeline com o nome do objeto — "
            "ele segmenta o que a câmera da mão vê da pose atual, então o objeto "
            "precisa estar visível daqui (se não estiver, volte à home/move_to_observe; "
            "não navegue a menos que o usuário peça para ir a um lugar). "
            "Fases individuais: segment_object → generate_grasps → plan_trajectory → execute_grasp. "
            "Para colocar/empilhar um objeto em cima de outro ('put/place/stack X on Y'): "
            "UMA chamada de pick_and_place, sem full_grasp_pipeline antes, com "
            "object_name (o que pegar) e target_name (sobre o quê soltar) — os dois "
            "precisam estar visíveis da pose home. "
            "Para soltar o objeto que JÁ está na garra sobre uma superfície em frente ao robô "
            "('put it down on the floor', 'put it on the table', depois de levá-lo até lá): "
            "place_on_surface com surface='floor' ou 'table' — ele mede a superfície com a "
            "profundidade, desce, abre o gripper e volta à home. Não use pick_and_place nem "
            "open_gripper para isso: pick_and_place pega um objeto e o empilha sobre outro "
            "objeto, e open_gripper solta de onde o braço estiver. "
            "Controle do gripper: open_gripper / close_gripper. "
            "Retornar à posição segura: move_to_home (abre o gripper, mas o mantém "
            "fechado se estiver segurando um objeto). "
            "Para levar um objeto segurado a outro lugar, só navegue: antes de a base "
            "andar o braço vai sozinho para a pose de carry, com o gripper fechado. "
            "move_to_observe aceita surface ('table'/'drawer'/'floor', default "
            "'table') para usar a pose calibrada daquela superfície — salve-as "
            "antes com save_arm_pose(name='observe_<surface>'); sem pose salva "
            "cai na pose default fixa. "
            "Para posicionar o braço manualmente: move_arm_forward/backward/"
            "left/right/up/down (nudge relativo) e rotate_ee_roll/pitch/yaw "
            "(rotação relativa do end-effector), ou arm_go_to_pose para uma "
            "pose absoluta explícita. Use get_arm_pose para saber onde o "
            "braço está agora, e save_arm_pose/go_to_arm_pose/list_arm_poses/"
            "delete_arm_pose para memorizar e reutilizar poses por nome. "
            "Um grasp é confirmado pela leitura do gripper que vem no resultado "
            "(arm_f1x em rad: 'segurando algo' = pegou; 'fechou no vazio' ou "
            "'travou quase aberto' = não pegou) — não use a câmera para isso. "
            "pick_and_place confere a pilha sozinho (segmenta o objeto de novo e compara "
            "o topo dele com o do alvo): 'Pilha confirmada' = empilhado; falha na "
            "'checagem da pilha' = não ficou em cima. "
            "Use spot_perception(action=verify_scene) só quando o resultado disser "
            "'Pilha não medida', ou para um grasp sem leitura do gripper."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": _ARM_ACTIONS,
                    "description": "Ação do braço a executar.",
                },
                "object_name": {
                    "type": "string",
                    "description": (
                        "Nome do objeto a pegar. Obrigatório para segment_object "
                        "e full_grasp_pipeline. Ex: 'cup', 'bottle', 'red box'."
                    ),
                },
                "target_name": {
                    "type": "string",
                    "description": (
                        "Para pick_and_place: objeto sobre o qual soltar object_name. "
                        "Ex: 'blue box'."
                    ),
                },
                "clearance_m": {
                    "type": "number", "minimum": 0.0, "maximum": 0.15,
                    "description": (
                        "Para pick_and_place: folga vertical entre a base do objeto "
                        "e o topo do alvo no momento de soltar, em metros (também "
                        "para place_on_surface: base do objeto -> superfície). Default 0.03."
                    ),
                },
                "close_gripper": {
                    "type": "boolean",
                    "description": (
                        "Para execute_grasp: true = fechar gripper (pegar objeto), "
                        "false = abrir (soltar). Default true."
                    ),
                },
                "surface": {
                    "type": "string",
                    "enum": ["table", "drawer", "floor"],
                    "description": (
                        "Para move_to_observe: qual pose de observação usar "
                        "(pose salva 'observe_<surface>', ou default fixo se "
                        "nenhuma foi salva ainda). Para place_on_surface: onde "
                        "soltar o objeto segurado ('table' ou 'floor'). Default 'table'."
                    ),
                },
                "step_m": {
                    "type": "number", "minimum": 0.01, "maximum": 0.5,
                    "description": (
                        "Distância do nudge relativo do end-effector, em metros. "
                        "Para move_arm_forward/backward/left/right/up/down. Default 0.05 (5cm)."
                    ),
                },
                "angle_deg": {
                    "type": "number", "minimum": -90.0, "maximum": 90.0,
                    "description": (
                        "Ângulo da rotação relativa do end-effector, em graus "
                        "(sinal define o sentido). Para rotate_ee_roll/pitch/yaw. Default 15."
                    ),
                },
                "x": {"type": "number", "description": "Posição X no frame body (metros). Obrigatório para arm_go_to_pose."},
                "y": {"type": "number", "description": "Posição Y no frame body (metros). Obrigatório para arm_go_to_pose."},
                "z": {"type": "number", "description": "Posição Z no frame body (metros). Obrigatório para arm_go_to_pose."},
                "roll_deg": {"type": "number", "description": "Roll absoluto do end-effector, em graus. Default 0."},
                "pitch_deg": {"type": "number", "description": "Pitch absoluto do end-effector, em graus. Default 0."},
                "yaw_deg": {"type": "number", "description": "Yaw absoluto do end-effector, em graus. Default 0."},
                "name": {
                    "type": "string",
                    "description": (
                        "Nome da pose de braço salva. Obrigatório para save_arm_pose, "
                        "go_to_arm_pose e delete_arm_pose."
                    ),
                },
                "description": {
                    "type": "string",
                    "description": "Descrição opcional da pose salva (save_arm_pose).",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _execute_action(self, action: str, kwargs: dict) -> str | list:
        # Gate mecânico: um lugar stale visitado e ainda não reconfirmado
        # visualmente bloqueia ações que assumem que o objeto/cena aqui é o
        # que se espera — não é mais só um aviso em texto que o LLM pode
        # escolher ignorar (ver SpotService.pending_scene_verification).
        if action in ("full_grasp_pipeline", "pick_and_place", "segment_object") and self._svc.pending_scene_verification:
            place = self._svc.pending_scene_verification
            return (
                f"Erro: '{place}' foi visitado mas está desatualizado e ainda não "
                "foi reconfirmado visualmente. Antes de assumir que o objeto/cena "
                "esperado ainda está aqui, chame spot_perception(action=verify_scene) "
                "ou spot_perception(action=describe_scene) para checar, ou "
                f"spot_location(action=confirm_location, name='{place}') se já checou."
            )

        # -- Pose do braço: nudges/rotação relativa, pose absoluta e memória
        # (self-contained — trata seu próprio _store/formatação; ver arm_pose_tool.py) --
        pose_result = await self._pose_actions.dispatch(action, kwargs)
        if pose_result is not None:
            return pose_result

        # -- Pipeline completo --
        if action == "full_grasp_pipeline":
            return await self._run_full_pipeline(kwargs)
        if action == "pick_and_place":
            if not kwargs.get("object_name") or not kwargs.get("target_name"):
                return "Erro: pick_and_place requer object_name e target_name."
            out = await PickAndPlacePipeline(self).run(
                kwargs["object_name"], kwargs["target_name"], kwargs.get("clearance_m", 0.03))
            # Only a failed place leaves the object in the hand (S3 trial 144: held after "execução do place");
            # a success or a failure before/at the grasp or at the stack check leaves the gripper empty.
            self._svc.holding_object = out.startswith("pick_and_place falhou em") and (
                "do place sobre" in out.splitlines()[0])
            return out

        # -- Fases individuais --
        if action == "segment_object":
            name = kwargs.get("object_name", "")
            if not name:
                return "Erro: segment_object requer object_name."
            result = await self._svc.segment_object(name)
            self._note_segmentation(name, _parse(result))

        elif action == "generate_grasps":
            result = await self._svc.generate_grasps()

        elif action == "plan_trajectory":
            result = await self._svc.plan_trajectory()

        elif action == "execute_grasp":
            result = await self._svc.execute_grasp(
                close_gripper=kwargs.get("close_gripper", True)
            )
            d = _parse(result)
            if kwargs.get("close_gripper", True):
                self._note_grasp("objeto manipulado", d)
            if d.get("status") == "ok" and d.get("holding_object") is not True:
                # Um close confirmado por arm_f1x já é a verificação do grasp;
                # um open (place) ou um close sem leitura do gripper pedem a
                # confirmação visual.
                self._svc.pending_grasp_verification = "objeto manipulado"

        elif action == "move_to_home":
            result = await self._svc.move_to_home()

        elif action == "move_to_carry":
            result = await self._svc.move_arm_to_carry()

        elif action == "place_on_surface":
            surface = kwargs.get("surface", "table")
            result = await self._svc.place_on_surface(surface, kwargs.get("clearance_m", 0.03))
            if _parse(result).get("status") == "ok":
                self._svc.holding_object = False

        elif action == "open_gripper":
            result = await self._svc.open_gripper()
            if _parse(result).get("status") == "ok":
                self._svc.holding_object = False

        elif action == "close_gripper":
            result = await self._svc.close_gripper()

        else:
            return f"Erro: ação '{action}' não tratada."

        self._store(action, result)
        return self._format(action, result)

    async def _run_full_pipeline(self, kwargs: dict) -> str:
        """
        Move o braço para home e executa as 4 fases em sequência (repete
        esse reset antes de cada tentativa, não só entre retries — ver
        comentário no loop abaixo). Se o SpotService tiver o OptiTrack
        configurado (frames de gripper/objeto definidos em spot_manifest.json),
        confirma o grasp por co-movimento rígido após a Fase 4 e, em caso de
        falha na verificação, reinicia o pipeline do zero (nova segmentação)
        até optitrack_max_retries vezes antes de desistir.
        """
        name = kwargs.get("object_name", "")
        if not name:
            return "Erro: full_grasp_pipeline requer object_name."

        verify = self._svc.optitrack_ready
        max_attempts = self._svc.optitrack_max_retries + 1 if verify else 1

        message = ""
        for attempt in range(1, max_attempts + 1):
            # Reset para a pose home ANTES de cada tentativa, incluindo a
            # primeira — não só entre retries. plan_trajectory (Fase 3, via
            # cuRobo) pode falhar em achar uma trajetória mesmo com goal
            # alcançável se o braço partir de uma configuração arbitrária
            # (confirmado no robô real: mesmo candidato falhou a partir da
            # pose de repouso e funcionou a partir da home). home também é a
            # pose desenhada para manter o objeto no campo de visão da câmera
            # da mão, então isso ajuda a segmentação (Fase 1) também.
            await self._svc.open_gripper()
            await self._svc.move_to_home()
            # Frame da câmera com o braço já parado na home: sem a espera, a retentativa
            # interna (OptiTrack ligado) segmentava ~1 s depois do home com uma imagem
            # ainda do movimento, e o grasp saía 14 cm fora (Cenário 5a trials 54/55,
            # 2026-10-15: segunda tentativa sempre fechava no ar).
            await asyncio.sleep(_HOME_SETTLE_S)

            ok, message = await self._attempt_grasp(name, verify_with_optitrack=verify)
            if ok:
                if max_attempts > 1:
                    message += f"\n(confirmado por OptiTrack na tentativa {attempt}/{max_attempts})"
                return message

        if max_attempts > 1:
            message += f"\n\nTodas as {max_attempts} tentativas falharam."
        return message

    async def _attempt_grasp(self, name: str, verify_with_optitrack: bool) -> tuple[bool, str]:
        """Uma execução das 4 fases do pipeline, mais a verificação OptiTrack
        quando configurada. Retorna (sucesso, mensagem)."""
        steps = []

        # Fase 1 — Segmentação
        r1 = await self._svc.segment_object(name)
        self._store("segment_object", r1)
        d1 = _parse(r1)
        self._note_segmentation(name, d1)
        if d1.get("status") != "ok":
            return False, f"Pipeline falhou na Fase 1 (segmentação): {d1.get('error')}"
        steps.append(f"Segmentação: {d1.get('points_width', '?')} pontos encontrados para '{name}'")

        # Fase 2 — Geração de grasps
        r2 = await self._svc.generate_grasps()
        self._store("generate_grasps", r2)
        d2 = _parse(r2)
        if d2.get("status") != "ok":
            return False, f"Pipeline falhou na Fase 2 (Contact GraspNet): {d2.get('error')}"
        steps.append(f"Grasps: {d2.get('n_poses', '?')} poses candidatas geradas")

        # Fase 3 — Planejamento
        r3 = await self._svc.plan_trajectory()
        self._store("plan_trajectory", r3)
        d3 = _parse(r3)
        if d3.get("status") != "ok":
            return False, f"Pipeline falhou na Fase 3 (cuRobo): {d3.get('error')}"
        tp = d3.get("target_pose", {}).get("position", {})
        steps.append(f"Trajetória: pose alvo em ({tp.get('x',0):.3f}, {tp.get('y',0):.3f}, {tp.get('z',0):.3f})")

        # Fase 4 — Execução
        r4 = await self._svc.execute_grasp(close_gripper=True)
        self._store("execute_grasp", r4)
        d4 = _parse(r4)
        self._note_grasp(name, d4)
        if d4.get("status") != "ok":
            return False, f"Pipeline falhou na Fase 4 (execução): {d4.get('error')}{_gripper_evidence(d4)}"
        if d4.get("holding_object") is False:
            return False, (
                f"Pipeline executou mas o gripper não segurou o objeto"
                f"{_gripper_evidence(d4)} — '{name}' não foi pego."
            )
        steps.append(f"Execução: braço movido e gripper fechado{_gripper_evidence(d4)}")

        # Cenário 5a (slippery): o operador puxa o objeto logo depois do close;
        # esta pausa antes do lift (carry ou verificação OptiTrack, igual nas
        # duas condições) dá tempo de reagir ao aviso -- o carry sozinho dura ~1 s.
        pull_window_s = float(os.environ.get("ROBOCLAW_GRASP_PULL_WINDOW_S", "0"))
        if pull_window_s > 0:
            await asyncio.sleep(pull_window_s)

        if verify_with_optitrack:
            r5 = await self._svc.verify_grasp_optitrack()
            self._store("verify_grasp_optitrack", r5)
            d5 = _parse(r5)
            if d5.get("status") != "ok":
                return False, f"Pipeline executou mas a verificação OptiTrack falhou: {d5.get('error')}"
            steps.append(
                f"Verificação OptiTrack: objeto acompanhou o gripper "
                f"(drift {d5.get('drift_m')}m ≤ {d5.get('tolerance_m')}m)"
            )

        elif os.environ.get("ROBOCLAW_LIFT_AFTER_GRASP") == "1":
            # Cenário 5a, verificação desligada: o mesmo lift que
            # verify_grasp_optitrack faz, sem a medição -- as duas condições
            # movem o braço igual depois do close e só a checagem difere.
            # Vertical, sem girar a garra: o carry (garra de para baixo para a
            # horizontal) derrubava o cubo pego pela ponta dos dedos (2026-10-13:
            # yellow cube perdido em 4/5 lifts de carry, 0/4 no lift vertical).
            r5 = await self._svc.arm_move_cartesian(dz=_POST_GRASP_LIFT_M)
            self._store("lift_after_grasp", r5)
            if _parse(r5).get("status") != "ok":
                return False, f"Pipeline executou mas o lift falhou: {_parse(r5).get('error')}"
            steps.append(f"Lift: braço subiu {_POST_GRASP_LIFT_M * 100:.0f} cm")

        lifted = verify_with_optitrack or os.environ.get("ROBOCLAW_LIFT_AFTER_GRASP") == "1"
        if lifted and d4.get("holding_object") is True:
            # A leitura do execute_grasp é de logo após o close; um objeto que
            # sai da garra no lift (puxado, escorregou) só aparece agora, com as
            # garras indo ao fim de curso (Cenário 5a trial 1, 2026-10-13: o
            # pipeline disse "pegou" com o cubo já fora da garra).
            await asyncio.sleep(_POST_LIFT_SETTLE_S)
            r6 = json.dumps({"status": "ok", "action": "check_gripper", **await self._svc.gripper_state()})
            self._store("check_gripper", r6)
            d6 = _parse(r6)
            self._note_grasp(name, d6)
            if d6.get("holding_object") is not True:
                return False, (
                    f"Pipeline executou, mas o objeto não está mais na garra depois do lift"
                    f"{_gripper_evidence(d6)} — '{name}' não foi pego."
                )
            steps.append(f"Garra conferida depois do lift{_gripper_evidence(d6)}")

        if not verify_with_optitrack and d4.get("holding_object") is not True:
            # A leitura de arm_f1x (garras paradas entre fechado e aberto) é a
            # confirmação do grasp; só sem essa leitura a confirmação é visual.
            self._svc.pending_grasp_verification = name

        message = (
            f"Pipeline completo para '{name}':\n" +
            "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps))
        )
        return True, message

    def _note_segmentation(self, name: str, data: dict) -> None:
        """Objeto não encontrado → movimentos da base recusados até o fim do
        turno (ver SpotTool._search_refusal); achado → liberado."""
        self._svc.object_not_found = None if data.get("status") == "ok" else name

    def _note_grasp(self, name: str, data: dict) -> None:
        """Guarda o último close que não pegou nada (falha de execução ou
        gripper vazio) — o AgentLoop anexa um aviso à resposta final que não
        reportar a falha (trial S3 91: execute_grasp falhou e o agente disse
        que o gripper confirmou o objeto). Um close que segurou limpa."""
        held = data.get("status") == "ok" and data.get("holding_object") is not False
        self._svc.failed_grasp = None if held else name
        # Read by spot_location's go_to_location (S7 hand-off): on arrival with an empty gripper it brings the
        # arm home so the hand camera sees the workspace; with an object held (or unknown) it leaves the arm alone.
        self._svc.holding_object = held

    @staticmethod
    def _format(action: str, result_json: str) -> str:
        data = _parse(result_json)
        if data.get("status") != "ok":
            return f"Erro em {action}: {data.get('error', 'desconhecido')}"

        msgs = {
            "segment_object":  lambda d: f"Segmentação completa: {d.get('points_width','?')} pontos de '{d.get('object_name','?')}' no frame {d.get('frame_id','?')}.",
            "generate_grasps": lambda d: f"{d.get('n_poses','?')} poses de grasp geradas pelo Contact GraspNet.",
            "plan_trajectory": lambda d: f"Trajetória planejada (cuRobo): pose alvo em frame '{d.get('target_pose',{}).get('frame_id','?')}'.",
            "execute_grasp":   lambda d: f"Execução concluída. Gripper: {d.get('gripper','?')}{_gripper_evidence(d)}.",
            "move_to_home":    lambda _: "Braço retornou à posição home. Gripper aberto (ou mantido fechado, se segurava um objeto).",
            "move_to_carry":   lambda _: "Braço em pose de carry. Pronto para navegar com o objeto.",
            "place_on_surface": lambda d: (f"Objeto solto sobre a superfície ({d.get('surface')}): desci "
                                           f"{d.get('descent_m')} m até {d.get('surface_z')} m (frame body), abri o "
                                           f"gripper e voltei à home."),
            "open_gripper":    lambda _: "Gripper aberto.",
            "close_gripper":   lambda _: "Gripper fechado.",
        }
        fn = msgs.get(action)
        return fn(data) if fn else result_json


# ---------------------------------------------------------------------------
# Grupo 3: Percepção — status de câmera
# ---------------------------------------------------------------------------

def _note_ignored_location(result: str | list, location: str | None) -> str | list:
    """O modelo manda `location` para verify_scene mesmo instruído a não
    mandar (S4). O schema aceita, para não gastar um turno com "invalid
    parameters", mas a resposta diz que foi ignorado — senão o modelo acharia
    que comparou com a foto do lugar salvo."""
    if not location:
        return result
    note = (f"(location='{location}' ignorado: esta ação só mostra a câmera atual. "
            f"Para comparar com a foto salva do lugar, use "
            f"spot_location(action='check_scene', name='{location}').)")
    if isinstance(result, list):
        return [{"type": "text", "text": note}, *result]
    return f"{note}\n{result}"

class SpotPerceptionTool(SpotTool):
    """
    Verifica o status das câmeras do Spot e a verificação visual de tarefa.

    Ações:
      camera_status — verifica se RGB, depth e camera_info estão disponíveis
                      (necessário antes de segment_object)
      verify_scene   — captura o frame atual da câmera hand para o LLM julgar
                       visualmente se o objetivo da tarefa foi realmente
                       alcançado, não apenas se cada tool reportou sucesso
                       (thesis S3.6.1: tool-level success != task-level success)
      describe_scene — captura o frame atual pra descrição livre da cena ou
                       pra responder uma pergunta específica sobre ela
                       (parâmetro opcional `question`), sem o enquadramento
                       de pós-verificação de verify_scene
    """

    _valid_actions = _PERCEPTION_ACTIONS

    @property
    def name(self) -> str:
        return "spot_perception"

    @property
    def description(self) -> str:
        return (
            "Verifica o status das câmeras do Spot usadas no pipeline de grasp. "
            "Use camera_status para confirmar que RGB, depth e camera_info estão "
            "disponíveis antes de executar segment_object ou full_grasp_pipeline. "
            "Use verify_scene após um grasp/place para visualmente confirmar o "
            "resultado antes de reportar sucesso ao usuário — cada tool retornar "
            "'ok' não garante que o objeto foi de fato seguro/posicionado "
            "corretamente (ele pode ter escorregado, por exemplo). "
            "Use describe_scene para descrever a cena atual livremente ou "
            "responder uma pergunta específica sobre o que a câmera está "
            "vendo agora (parâmetro question opcional) — não pressupõe que "
            "uma tarefa acabou de ser executada. Qualquer pergunta sobre o "
            "que existe/está visível agora (ex: 'o que tem na mesa', 'o que "
            "você está vendo') é percepção pura — vá direto para "
            "describe_scene. Não trate um substantivo genérico na pergunta "
            "(ex: 'mesa') como referência a um lugar salvo em spot_location, "
            "mesmo que exista um lugar com nome parecido (ex: 'Table A'); só "
            "use spot_location quando o comando pedir explicitamente para ir "
            "até/navegar para um lugar. verify_scene e describe_scene só olham "
            "a câmera atual e não aceitam location/name — para comparar com a "
            "foto de um lugar salvo, use spot_location(action='check_scene', name=...)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": _PERCEPTION_ACTIONS,
                    "description": "Ação de percepção.",
                },
                "question": {
                    "type": "string",
                    "description": (
                        "Para describe_scene: pergunta específica sobre a cena atual "
                        "(ex.: 'What color is the cup?'). Se omitido, pede uma "
                        "descrição geral da cena."
                    ),
                },
                "location": {
                    "type": "string",
                    "description": (
                        "Não usado: verify_scene/describe_scene só olham a câmera "
                        "atual. Para comparar com a foto de um lugar salvo, use "
                        "spot_location(action='check_scene', name=...)."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _execute_action(self, action: str, kwargs: dict) -> str | list:
        if action in ("verify_scene", "describe_scene"):
            result = (await self._verify_scene() if action == "verify_scene"
                      else await self._describe_scene(kwargs.get("question")))
            return _note_ignored_location(result, kwargs.get("location"))

        if action == "camera_status":
            result = await self._camera_status()
        else:
            return f"Erro: ação '{action}' não tratada."

        self._store(action, result)
        return self._format_perception(action, result)

    async def _verify_scene(self) -> str | list:
        """Captura o frame atual para verificação visual de tarefa pelo LLM."""
        b64 = self._svc.get_camera_jpeg_b64()
        if b64 is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.IMAGE_CAPTURE,
                "error": "Nenhum frame de câmera disponível para verificação visual.",
            })
        self._svc.pending_scene_verification = None
        self._svc.pending_grasp_verification = None
        return [
            {"type": "text", "text": (
                "Current hand-camera view, captured for task-outcome verification. "
                "Visually check whether the intended task objective was actually "
                "achieved — not just whether each tool call reported success — "
                "before telling the user the task succeeded."
            )},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]

    async def _describe_scene(self, question: str | None) -> str | list:
        """Captura o frame atual pra descrição livre ou VQA sobre a cena, sem
        o enquadramento de pós-verificação de _verify_scene."""
        b64 = self._svc.get_camera_jpeg_b64()
        if b64 is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.IMAGE_CAPTURE,
                "error": "Nenhum frame de câmera disponível para descrever a cena.",
            })
        self._svc.pending_scene_verification = None
        self._svc.pending_grasp_verification = None
        prompt = (
            f"Current hand-camera view. Answer the following question about "
            f"what you actually see — do not invent objects that are not "
            f"visible: {question.strip()}"
            if question and question.strip()
            else "Current hand-camera view. Describe what you actually see, "
                 "concisely — do not invent objects that are not visible."
        )
        return [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]

    async def _camera_status(self) -> str:
        """Verifica se os três streams de câmera estão disponíveis."""
        return self._svc.camera_status()

    @staticmethod
    def _format_perception(action: str, result_json: str) -> str:
        data = _parse(result_json)
        if action == "camera_status":
            if data.get("ready_for_grasp"):
                return "Câmeras prontas: RGB ✓, Depth ✓, CameraInfo ✓. Pipeline de grasp pode ser executado."
            missing = data.get("missing_streams", [])
            return (
                f"Câmeras NÃO prontas. Streams em falta: {', '.join(missing)}. "
                "Verifique se o driver do Spot e os tópicos de câmera estão ativos."
            )
        return result_json


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Espera entre o fim do lift e a releitura do gripper: as garras de um objeto
# que acabou de sair ainda estão fechando.
_POST_LIFT_SETTLE_S = 0.5
# Espera depois do move_to_home, antes de segmentar (ver _run_full_pipeline).
_HOME_SETTLE_S = 1.5
# Lift depois do grasp (Cenário 5a): o mesmo de SpotService.verify_grasp_optitrack.
_POST_GRASP_LIFT_M = 0.15


def _gripper_evidence(data: dict) -> str:
    """Leitura de arm_f1x após um close (ver gripper_state.py), se houver."""
    holding = data.get("holding_object")
    if holding is None:
        return ""
    state = {
        "holding": "segurando algo",
        "closed_empty": "fechou no vazio",
        "stalled_open": "travou quase aberto, sem pegar",
    }.get(data.get("gripper_state"), "segurando algo" if holding else "não segurou nada")
    return f" ({state}: arm_f1x={data.get('gripper_position_rad')} rad)"


def _parse(result_json: str) -> dict:
    try:
        return json.loads(result_json)
    except (json.JSONDecodeError, TypeError):
        return {}


# ---------------------------------------------------------------------------
# Grupo 4: Localização — lugares nomeados. SpotLocationTool mora em
# location_tool.py (importado acima) para manter este módulo abaixo do
# limite de 1000 linhas do projeto.
# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_spot_tools(
    spot_service: Any,
    episode_memory: Any = None,
    location_memory: Any = None,
    skill_library: Any = None,
    staleness_policy: Any = None,
    arm_pose_memory: Any = None,
    nav_max_attempts: int | None = None,
) -> list[SpotTool]:
    """
    Instancia todos os tools do Spot.

    Args:
        spot_service:     instância de SpotService
        episode_memory:   instância de RoboClawMemory (opcional)
        location_memory:  instância de LocationMemory (opcional)
                          Se None, cria uma com o path default.
        skill_library:    instância de SkillLibrary (opcional)
                          Se None, cria uma com o path default.
        staleness_policy: instância de StalenessPolicy (opcional)
                          Se None, desabilitada (comportamento inalterado).
        arm_pose_memory:  instância de ArmPoseMemory (opcional)
                          Se None, cria uma com o path default.
        nav_max_attempts: tentativas de navigate_to_pose por navegação
                          (spot.navigation.max_attempts). Se None, mantém
                          o default de SpotTool (2); 1 desliga o retry.

    Returns:
        Lista com 6 tools prontos para o ToolRegistry — os cinco grupos de
        ações primitivas mais spot_skill, que compõe as ações dos outros
        cinco em skills nomeadas reutilizáveis (ver skill_tool.py).
    """
    from roboclaw.embodied.spot.arm_pose_memory import ArmPoseMemory
    from roboclaw.embodied.spot.location_memory import LocationMemory
    from roboclaw.embodied.spot.location_staleness import StalenessPolicy
    from roboclaw.embodied.spot.skill_library import SkillLibrary
    from roboclaw.embodied.spot.skill_tool import SpotSkillTool

    lm = location_memory or LocationMemory()
    lib = skill_library or SkillLibrary()
    staleness = staleness_policy or StalenessPolicy()
    pm = arm_pose_memory or ArmPoseMemory()
    kw = {"spot_service": spot_service, "episode_memory": episode_memory}

    base = SpotBaseTool(**kw)
    arm = SpotArmTool(**kw, arm_pose_memory=pm)
    perception = SpotPerceptionTool(**kw)
    location = SpotLocationTool(**kw, location_memory=lm, staleness_policy=staleness)
    localization = SpotLocalizationTool(**kw, location_memory=lm)
    tool_registry = {
        "spot_base": base,
        "spot_arm": arm,
        "spot_perception": perception,
        "spot_location": location,
        "spot_localization": localization,
    }
    # Comma-separated tool names to leave out of a session (e.g. spot_localization
    # for grasping sessions run without AMCL, where a permanently "degraded"
    # verdict sent the agent into relocalize loops instead of the task).
    disabled = {n.strip() for n in os.environ.get("ROBOCLAW_DISABLED_SPOT_TOOLS", "").split(",") if n.strip()}
    tool_registry = {name: t for name, t in tool_registry.items() if name not in disabled}
    skill = SpotSkillTool(**kw, skill_library=lib, tool_registry=tool_registry)
    tools = [*tool_registry.values(), skill]
    if nav_max_attempts is not None:
        for tool in tools:
            tool._nav_max_attempts = max(1, int(nav_max_attempts))
    return tools
