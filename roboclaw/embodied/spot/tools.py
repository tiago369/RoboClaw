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

import json
from typing import Any

from roboclaw.agent.tools.base import Tool
from roboclaw.embodied.spot.failures import FailureCategory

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
    "move_to_home",         # Move braço para home e abre gripper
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
# Base
# ---------------------------------------------------------------------------

class SpotTool(Tool):
    #: Overridden per subclass with its own _*_ACTIONS list.
    _valid_actions: list[str] = []

    def __init__(self, spot_service: Any, episode_memory: Any = None) -> None:
        self._svc = spot_service
        self._mem = episode_memory

    async def execute(self, **kwargs: Any) -> str | list:
        action = kwargs.get("action", "")
        if action not in self._valid_actions:
            return f"Erro: ação desconhecida '{action}' para {self.name}."
        mem_context = self._retrieve(action, kwargs)
        result = await self._execute_action(action, kwargs)
        return self._append_memory(result, mem_context)

    async def _execute_action(self, action: str, kwargs: dict) -> str | list:
        raise NotImplementedError

    @staticmethod
    def _append_memory(result: str | list, mem_context: str) -> str | list:
        # Multimodal results (e.g. visual verification images) can't be
        # string-concatenated — only text results get memory context appended.
        if not mem_context or not isinstance(result, str):
            return result
        return f"{result}\n\n{mem_context}"

    def _retrieve(self, action: str, kwargs: dict) -> str:
        """Busca experiência passada relevante (kind='task', exclui resets do EAP)."""
        if self._mem is None:
            return ""
        query = f"{action} {' '.join(str(v) for v in kwargs.values())}"
        return self._mem.retrieve(query, top_k=3, as_context_string=True, kind="task")

    def _store(self, action: str, result_json: str, extra: dict | None = None) -> None:
        if self._mem is None:
            return
        try:
            data = json.loads(result_json)
        except (json.JSONDecodeError, TypeError):
            data = {}
        outcome = "success" if data.get("status") == "ok" else "failed"
        env = {k: v for k, v in data.items() if k != "status"}
        if extra:
            env.update(extra)
        self._mem.store(subtask=action, outcome=outcome, env_state=env)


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
            result = await self._svc.navigate_to_pose(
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
            return f"Navegação completa: destino ({t.get('x', 0):.2f}, {t.get('y', 0):.2f})."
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
      move_to_home   → pose home + abre gripper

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
            "Para pegar um objeto: use full_grasp_pipeline com o nome do objeto. "
            "Fases individuais: segment_object → generate_grasps → plan_trajectory → execute_grasp. "
            "Controle do gripper: open_gripper / close_gripper. "
            "Retornar à posição segura: move_to_home. "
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
            "Após um grasp/place, cada tool retornar 'ok' não garante que o "
            "objeto foi de fato seguro ou posicionado corretamente — use "
            "spot_perception(action=verify_scene) para confirmar visualmente "
            "antes de reportar sucesso ao usuário."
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
                        "nenhuma foi salva ainda). Default 'table'."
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
        # -- Pose do braço: nudges/rotação relativa, pose absoluta e memória
        # (self-contained — trata seu próprio _store/formatação; ver arm_pose_tool.py) --
        pose_result = await self._pose_actions.dispatch(action, kwargs)
        if pose_result is not None:
            return pose_result

        # -- Pipeline completo --
        if action == "full_grasp_pipeline":
            return await self._run_full_pipeline(kwargs)

        # -- Fases individuais --
        if action == "segment_object":
            name = kwargs.get("object_name", "")
            if not name:
                return "Erro: segment_object requer object_name."
            result = await self._svc.segment_object(name)

        elif action == "generate_grasps":
            result = await self._svc.generate_grasps()

        elif action == "plan_trajectory":
            result = await self._svc.plan_trajectory()

        elif action == "execute_grasp":
            result = await self._svc.execute_grasp(
                close_gripper=kwargs.get("close_gripper", True)
            )

        elif action == "move_to_home":
            result = await self._svc.move_to_home()

        elif action == "move_to_carry":
            result = await self._svc.move_arm_to_carry()

        elif action == "open_gripper":
            result = await self._svc.open_gripper()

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
        if d4.get("status") != "ok":
            return False, f"Pipeline falhou na Fase 4 (execução): {d4.get('error')}"
        steps.append("Execução: braço movido e gripper fechado")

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

        message = (
            f"Pipeline completo para '{name}':\n" +
            "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps))
        )
        return True, message

    @staticmethod
    def _format(action: str, result_json: str) -> str:
        data = _parse(result_json)
        if data.get("status") != "ok":
            return f"Erro em {action}: {data.get('error', 'desconhecido')}"

        msgs = {
            "segment_object":  lambda d: f"Segmentação completa: {d.get('points_width','?')} pontos de '{d.get('object_name','?')}' no frame {d.get('frame_id','?')}.",
            "generate_grasps": lambda d: f"{d.get('n_poses','?')} poses de grasp geradas pelo Contact GraspNet.",
            "plan_trajectory": lambda d: f"Trajetória planejada (cuRobo): pose alvo em frame '{d.get('target_pose',{}).get('frame_id','?')}'.",
            "execute_grasp":   lambda d: f"Execução concluída. Gripper: {d.get('gripper','?')}.",
            "move_to_home":    lambda _: "Braço retornou à posição home. Gripper aberto.",
            "move_to_carry":   lambda _: "Braço em pose de carry. Pronto para navegar com o objeto.",
            "open_gripper":    lambda _: "Gripper aberto.",
            "close_gripper":   lambda _: "Gripper fechado.",
        }
        fn = msgs.get(action)
        return fn(data) if fn else result_json


# ---------------------------------------------------------------------------
# Grupo 3: Percepção — status de câmera
# ---------------------------------------------------------------------------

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
            "uma tarefa acabou de ser executada."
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
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _execute_action(self, action: str, kwargs: dict) -> str | list:
        if action == "verify_scene":
            return await self._verify_scene()

        if action == "describe_scene":
            return await self._describe_scene(kwargs.get("question"))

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

def _parse(result_json: str) -> dict:
    try:
        return json.loads(result_json)
    except (json.JSONDecodeError, TypeError):
        return {}


# ---------------------------------------------------------------------------
# Grupo 4: Localização — lugares nomeados
# ---------------------------------------------------------------------------

_LOCATION_ACTIONS = [
    "save_location",        # salva posição atual ou coordenadas fornecidas com um nome
    "go_to_location",       # navega para um lugar pelo nome
    "list_locations",       # lista todos os lugares salvos
    "save_current_as",      # salva a posição atual do robô com um nome
    "delete_location",      # remove um lugar salvo
    "confirm_location",     # reconfirma que um lugar salvo ainda reflete a realidade
    "check_scene",          # compara a cena atual com a foto de referência do lugar
]


class SpotLocationTool(SpotTool):
    """
    Gerencia lugares nomeados e navega para eles.

    Permite ao agente lembrar e reutilizar posições no mapa sem precisar
    de coordenadas explícitas. Essencial para tarefas como:
      "vá para a mesa da cozinha e traga o martelo"

    Um lugar salvo é uma afirmação congelada no tempo sobre o ambiente — o
    ambiente pode ter mudado desde então (móveis, objetos, layout). Se
    `spot.location_staleness` estiver configurado no manifest, go_to_location
    avisa quando o lugar não é reconfirmado há muito tempo; confirm_location
    reseta esse relógio depois que o agente checa visualmente que o lugar
    ainda corresponde ao que foi salvo. check_scene vai além do relógio: usa
    a foto de referência salva em save_current_as/confirm_location para dar
    um sinal visual de verdade sobre mudança de cena, não só uma estimativa
    baseada em tempo decorrido.

    Ações:
      save_location     — salva (x, y, yaw_deg) com um nome descritivo
      go_to_location    — navega até um lugar salvo pelo nome
      list_locations    — lista todos os lugares conhecidos
      save_current_as   — salva posição atual do robô com um nome (com foto de referência, se a câmera estiver disponível)
      delete_location   — remove um lugar da memória
      confirm_location  — reconfirma um lugar como atual (reseta a idade, atualiza a foto de referência se disponível)
      check_scene       — compara a foto de referência do lugar com a câmera atual, para o LLM julgar se a cena mudou
    """

    def __init__(
        self,
        spot_service: Any,
        location_memory: Any,
        episode_memory: Any = None,
        staleness_policy: Any = None,
    ) -> None:
        super().__init__(spot_service, episode_memory)
        self._lm = location_memory
        from roboclaw.embodied.spot.location_staleness import StalenessPolicy
        self._staleness = staleness_policy or StalenessPolicy()

    _valid_actions = _LOCATION_ACTIONS

    @property
    def name(self) -> str:
        return "spot_location"

    @property
    def description(self) -> str:
        return (
            "Gerencia lugares nomeados e navega para eles. "
            "Use save_location para registrar uma posição com nome descritivo. "
            "Use go_to_location para navegar até um lugar pelo nome (ex: 'mesa da cozinha'). "
            "Use list_locations para ver todos os lugares conhecidos. "
            "Use save_current_as para salvar onde o robô está agora. "
            "Se go_to_location avisar que o lugar está desatualizado (stale), "
            "use check_scene para uma comparação visual direta contra a foto "
            "salva do lugar (mais forte que só confiar no aviso de tempo), ou "
            "spot_perception(verify_scene) para julgar a cena atual sozinha. "
            "Depois de confirmar, chame confirm_location para reconfirmar o lugar."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": _LOCATION_ACTIONS,
                    "description": "Ação de localização a executar.",
                },
                "name": {
                    "type": "string",
                    "description": "Nome do lugar. Ex: 'mesa da cozinha', 'origem', 'prateleira B'.",
                },
                "x": {"type": "number", "description": "Coordenada X no frame map (metros)."},
                "y": {"type": "number", "description": "Coordenada Y no frame map (metros)."},
                "yaw_deg": {"type": "number", "description": "Orientação em graus. Default 0."},
                "description": {
                    "type": "string",
                    "description": "Descrição opcional do lugar.",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _execute_action(self, action: str, kwargs: dict) -> str | list:
        if action == "save_location":
            return self._save_location(kwargs)

        elif action == "go_to_location":
            return await self._go_to_location(kwargs)

        elif action == "list_locations":
            return self._list_locations()

        elif action == "save_current_as":
            return await self._save_current_as(kwargs)

        elif action == "delete_location":
            return self._delete_location(kwargs)

        elif action == "confirm_location":
            return await self._confirm_location(kwargs)

        elif action == "check_scene":
            return await self._check_scene(kwargs)

        return f"Erro: ação '{action}' não tratada."

    def _save_location(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: save_location requer um name."
        if "x" not in kwargs or "y" not in kwargs:
            return "Erro: save_location requer x e y."
        self._lm.save(
            name=name,
            x=kwargs["x"],
            y=kwargs["y"],
            yaw_deg=kwargs.get("yaw_deg", 0.0),
            description=kwargs.get("description", ""),
        )
        return f"Lugar '{name}' salvo em ({kwargs['x']:.2f}, {kwargs['y']:.2f}, yaw={kwargs.get('yaw_deg', 0):.1f}°)."

    async def _go_to_location(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: go_to_location requer um name."
        loc = self._lm.get(name)
        if loc is None:
            known = [v["name"] for v in self._lm.list_all()]
            known_str = ", ".join(f"'{n}'" for n in known) if known else "nenhum"
            return (
                f"Lugar '{name}' não encontrado na memória. "
                f"Lugares conhecidos: {known_str}. "
                f"Use save_location para registrar este lugar primeiro."
            )
        result = await self._svc.navigate_to_pose(
            x=loc["x"],
            y=loc["y"],
            yaw_deg=loc.get("yaw_deg", 0.0),
            frame_id=loc.get("frame_id", "map"),
        )
        data = _parse(result)
        if data.get("status") == "ok":
            self._store("go_to_location", result, {"location_name": name})
            arrived = f"Cheguei em '{loc['name']}' ({loc['x']:.2f}, {loc['y']:.2f})."
            if self._is_stale(loc):
                arrived += (
                    f"\n\nAviso: este lugar não é reconfirmado há mais de "
                    f"{self._staleness.max_age_hours:.0f}h — o ambiente pode ter "
                    f"mudado. Use spot_perception(verify_scene) para checar "
                    f"visualmente antes de assumir que o que você espera "
                    f"encontrar aqui ainda está correto, depois chame "
                    f"confirm_location(name='{loc['name']}')."
                )
            return arrived
        return f"Erro ao navegar para '{name}': {data.get('error', 'desconhecido')}"

    def _is_stale(self, loc: dict) -> bool:
        last_verified = loc.get("last_verified_at", loc.get("saved_at", 0))
        return self._staleness.is_stale(last_verified)

    def _list_locations(self) -> str:
        locs = self._lm.list_all()
        if not locs:
            return "Nenhum lugar salvo ainda. Use save_location ou save_current_as para registrar posições."
        lines = ["Lugares conhecidos:"]
        for loc in locs:
            desc = f" — {loc['description']}" if loc.get("description") else ""
            stale_tag = " [desatualizado]" if self._is_stale(loc) else ""
            lines.append(
                f"  • '{loc['name']}': ({loc['x']:.2f}, {loc['y']:.2f}, {loc.get('yaw_deg', 0):.1f}°)"
                f"{desc}{stale_tag}"
            )
        return "\n".join(lines)

    async def _save_current_as(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: save_current_as requer um name."

        # Tenta obter posição atual via odom
        pos = await self._get_current_position()
        if pos is None:
            return (
                "Não foi possível obter a posição atual do robô. "
                "Use save_location com x e y explícitos."
            )

        self._lm.save(
            name=name,
            x=pos["x"],
            y=pos["y"],
            yaw_deg=pos.get("yaw_deg", 0.0),
            description=kwargs.get("description", "salvo automaticamente"),
            reference_image_b64=self._svc.get_camera_jpeg_b64(),
        )
        return (
            f"Posição atual salva como '{name}': "
            f"({pos['x']:.2f}, {pos['y']:.2f}, yaw={pos.get('yaw_deg', 0):.1f}°)."
        )

    def _delete_location(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: delete_location requer um name."
        if self._lm.delete(name):
            return f"Lugar '{name}' removido da memória."
        return f"Lugar '{name}' não encontrado."

    async def _confirm_location(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: confirm_location requer um name."
        image = self._svc.get_camera_jpeg_b64()
        if self._lm.mark_verified(name, reference_image_b64=image):
            note = "" if image else " (sem foto de referência atualizada — câmera indisponível agora)"
            return f"Lugar '{name}' reconfirmado como atual.{note}"
        return f"Lugar '{name}' não encontrado."

    async def _check_scene(self, kwargs: dict) -> str | list:
        """Compara a foto de referência do lugar (salva em save_current_as
        ou confirm_location) com a câmera atual — um sinal visual de
        verdade sobre mudança de cena, complementar ao aviso baseado em
        tempo do go_to_location (spot.location_staleness)."""
        name = kwargs.get("name", "")
        if not name:
            return "Erro: check_scene requer um name."
        loc = self._lm.get(name)
        if loc is None:
            return f"Lugar '{name}' não encontrado."

        reference = loc.get("reference_image_b64")
        if not reference:
            return (
                f"Lugar '{name}' não tem foto de referência salva ainda. "
                "Use save_current_as ou confirm_location estando no local "
                "para capturar uma."
            )

        current = self._svc.get_camera_jpeg_b64()
        if not current:
            return (
                f"Não foi possível capturar a câmera atual para comparar com "
                f"a referência de '{loc['name']}' — sem frame disponível agora."
            )

        return [
            {"type": "text", "text": (
                f"Duas imagens do lugar '{loc['name']}': a primeira é a foto de "
                "referência salva anteriormente; a segunda é a câmera agora. "
                "Compare visualmente e julgue se a cena mudou de forma "
                "relevante (objetos removidos/adicionados/movidos, layout "
                "diferente) — não apenas diferenças triviais de iluminação ou "
                "ângulo."
            )},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{reference}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{current}"}},
        ]

    async def _get_current_position(self) -> dict | None:
        """Posição atual do robô via /odom — delega a SpotService.get_current_pose(),
        que também é usado pelo geofence de segurança para checar
        movimentos relativos (não duplica mais a leitura de odom aqui)."""
        return await self._svc.get_current_pose()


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

    Returns:
        Lista com 5 tools prontos para o ToolRegistry — os quatro grupos de
        ações primitivas mais spot_skill, que compõe as ações dos outros
        quatro em skills nomeadas reutilizáveis (ver skill_tool.py).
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
    tool_registry = {
        "spot_base": base,
        "spot_arm": arm,
        "spot_perception": perception,
        "spot_location": location,
    }
    skill = SpotSkillTool(**kw, skill_library=lib, tool_registry=tool_registry)
    return [base, arm, perception, location, skill]
