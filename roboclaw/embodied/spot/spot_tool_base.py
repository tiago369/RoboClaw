"""
spot_tool_base.py
==================
SpotTool — base comum aos grupos de tools do Spot (dispatch por `action`,
memória episódica). Extraído de tools.py para manter os módulos de tool
abaixo do limite de 1000 linhas do projeto (mesmo motivo da extração de
ArmPoseActions para arm_pose_tool.py) — e para que location_tool.py também
possa herdar de SpotTool sem criar um import circular com tools.py.
"""
from __future__ import annotations

import json
import math
from typing import Any

from roboclaw.agent.tools.base import Tool
from roboclaw.embodied.spot.failures import FailureCategory

# Timeout do Nav2 cresce com a distância: um limite fixo de 60s cancelava
# trajetos longos com obstáculos (trial 41: 6,8 m com cones).
_NAV_BASE_TIMEOUT_S = 60.0
_NAV_TIMEOUT_S_PER_M = 15.0
# Default de spot.navigation.max_attempts (manifest) — 1 desliga o retry
# interno e deixa a recuperação inteiramente para o agente.
_NAV_MAX_ATTEMPTS = 2
_NO_RETRY = (FailureCategory.OUT_OF_BOUNDS, FailureCategory.LOCALIZATION)


class SpotTool(Tool):
    #: Overridden per subclass with its own _*_ACTIONS list.
    _valid_actions: list[str] = []
    #: Tentativas de navigate_to_pose em _navigate — create_spot_tools
    #: sobrescreve com spot.navigation.max_attempts do manifest.
    _nav_max_attempts: int = _NAV_MAX_ATTEMPTS
    #: Ações que movem a base por comando relativo/coordenada — recusadas
    #: enquanto um objeto pedido não foi encontrado (ver _search_refusal).
    _search_motion_actions: frozenset[str] = frozenset()

    def __init__(self, spot_service: Any, episode_memory: Any = None) -> None:
        self._svc = spot_service
        self._mem = episode_memory

    async def execute(self, **kwargs: Any) -> str | list:
        action = kwargs.get("action", "")
        if action not in self._valid_actions:
            return f"Erro: ação desconhecida '{action}' para {self.name}."
        if action in self._search_motion_actions and self._svc.object_not_found:
            return self._search_refusal(action, self._svc.object_not_found)
        mem_context = self._retrieve(action, kwargs)
        result = await self._execute_action(action, kwargs)
        return self._append_memory(result, mem_context)

    @staticmethod
    def _search_refusal(action: str, object_name: str) -> str:
        """Depois de a segmentação não achar o objeto, o agente girava/andava
        a base para procurá-lo (S3 trial 89, 2026-10-01: rotate 15° após 3
        misses do Gemini) mesmo com a regra no prompt — às cegas, sem desvio
        de obstáculos. Recusado mecanicamente até o fim do turno (o AgentLoop
        limpa object_not_found a cada mensagem nova do usuário)."""
        return (
            f"Erro: {action} recusado — '{object_name}' não foi encontrado pela câmera "
            "nesta tarefa, e mover a base para procurá-lo não foi pedido. Diga ao "
            f"usuário que '{object_name}' não está visível daqui."
        )

    async def _execute_action(self, action: str, kwargs: dict) -> str | list:
        raise NotImplementedError

    async def _navigate(self, x: float, y: float, yaw_deg: float, frame_id: str) -> str:
        """navigate_to_pose com timeout proporcional à distância restante e
        até _nav_max_attempts tentativas (default 2) se falhar (timeout ou Nav2
        ABORTED/rejeitado). Bloqueio do geofence e localização degradada não
        são repetidos — repetir não muda nada; a localização se recupera com
        spot_localization(relocalize). Se todas falharem, o erro devolvido
        traz a mensagem exata de cada tentativa. O JSON devolvido sempre traz
        nav_attempts e attempt_errors — um sucesso na 2ª tentativa não pode
        esconder a 1ª falha do episódio nem do agente."""
        errors: list[str] = []
        for attempt in range(1, max(1, self._nav_max_attempts) + 1):
            timeout_s = await self._nav_timeout_s(x, y)
            result = await self._svc.navigate_to_pose(
                x=x, y=y, yaw_deg=yaw_deg, frame_id=frame_id, timeout_s=timeout_s,
            )
            data = json.loads(result)
            if data.get("status") == "ok" or data.get("failure_category") in _NO_RETRY:
                break
            errors.append(f"tentativa {attempt}: {data.get('error', 'desconhecido')}")
        else:
            data["error"] = "; ".join(errors)
        data["nav_attempts"] = attempt
        data["attempt_errors"] = errors
        return json.dumps(data)

    @staticmethod
    def _nav_retry_note(data: dict) -> str:
        """Aviso ao agente quando _navigate só chegou após repetir a navegação."""
        if data.get("status") != "ok" or not data.get("attempt_errors"):
            return ""
        return (
            f" Chegou só na tentativa {data['nav_attempts']} — falhas anteriores: "
            f"{'; '.join(data['attempt_errors'])}."
        )

    async def _nav_timeout_s(self, x: float, y: float) -> float:
        pose = await self._svc.get_current_pose()
        if pose is None:  # posição desconhecida — sem distância para escalar
            return _NAV_BASE_TIMEOUT_S
        dist = math.hypot(x - pose["x"], y - pose["y"])
        return round(_NAV_BASE_TIMEOUT_S + _NAV_TIMEOUT_S_PER_M * dist, 1)

    @staticmethod
    def _append_memory(result: str | list, mem_context: str) -> str | list:
        # Multimodal results (e.g. visual verification images) can't be
        # string-concatenated — only text results get memory context appended.
        if not mem_context or not isinstance(result, str):
            return result
        # Rotulado: no trial S3 91 o agente leu um "holding" de um episódio
        # antigo como se fosse o resultado deste grasp (que tinha falhado).
        return (
            f"{result}\n\n(O resultado DESTA chamada é o texto acima. Os episódios "
            f"abaixo são de execuções ANTERIORES e não descrevem esta chamada.)\n{mem_context}"
        )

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
        # Um close que não segurou nada é uma falha da tarefa, mesmo com o
        # braço tendo executado ("ok" do hardware).
        ok = data.get("status") == "ok" and data.get("holding_object") is not False
        outcome = "success" if ok else "failed"
        env = {k: v for k, v in data.items() if k != "status"}
        if data.get("status") == "ok" and not ok:
            env.setdefault("failure_category", FailureCategory.GRASP)
        if extra:
            env.update(extra)
        self._mem.store(subtask=action, outcome=outcome, env_state=env)
