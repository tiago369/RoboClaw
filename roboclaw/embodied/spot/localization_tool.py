"""
localization_tool.py
=====================
SpotLocalizationTool — deixa o agente medir e recuperar a localização do
robô no mapa (ver localization_monitor.py e relocalizer.py no SpotService).

Por que é uma tool própria: com a localização degradada, SpotService recusa
qualquer movimento da base, e o Nav2 pode reportar SUCCEEDED no lugar
errado. A navegação só volta a funcionar depois de relocalizar — e isso é
uma decisão que o agente precisa conseguir tomar (e relatar com números).
"""
from __future__ import annotations

import json
from typing import Any

from roboclaw.embodied.spot.spot_tool_base import SpotTool

_LOCALIZATION_ACTIONS = [
    "localization_status",  # aderência do laser ao mapa + veredito ok/degraded
    "relocalize",           # recupera a localização (auto/local/global/from_location)
]

_RELOCALIZE_METHODS = ["auto", "local", "global", "from_location"]


class SpotLocalizationTool(SpotTool):
    """
    Ações:
      localization_status — mede a aderência do laser ao mapa (% dos pontos
                            do /scan sobre paredes/obstáculos do /map);
                            ok ≥ 60%, degraded abaixo
      relocalize          — method: auto (default: local, e global se o local
                            não bastar), local (erro até ~1 m, sem mover o
                            robô), global (gira 360° no lugar; erro grande ou
                            desconhecido), from_location (pose de um lugar
                            salvo — só com evidência externa de que o robô
                            está lá, ex.: o usuário disse)
    """

    def __init__(self, spot_service: Any, location_memory: Any, episode_memory: Any = None) -> None:
        super().__init__(spot_service, episode_memory)
        self._lm = location_memory

    _valid_actions = _LOCALIZATION_ACTIONS

    @property
    def name(self) -> str:
        return "spot_localization"

    @property
    def description(self) -> str:
        return (
            "Mede e recupera a localização do robô no mapa. Use "
            "localization_status quando uma navegação falhar (ABORTED, timeout "
            "ou 'localização degradada') — ele devolve a aderência do laser ao "
            "mapa (ok ≥ 60%). Se estiver degradada, o robô recusa qualquer "
            "movimento da base até você chamar relocalize (method 'auto' "
            "tenta o local e, se não bastar, o global com giro de 360° no "
            "lugar). Depois de relocalizar com sucesso, tente a navegação de "
            "novo. Se relocalize falhar, pare e informe o usuário com os "
            "números. Use method='from_location' com name só quando houver "
            "evidência externa de onde o robô está (ex.: o usuário disse) — "
            "não com base na comparação de cena."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": _LOCALIZATION_ACTIONS,
                    "description": "Ação de localização.",
                },
                "method": {
                    "type": "string",
                    "enum": _RELOCALIZE_METHODS,
                    "description": "Para relocalize: método de recuperação. Default 'auto'.",
                },
                "name": {
                    "type": "string",
                    "description": "Para relocalize com method='from_location': nome do lugar salvo onde o robô está.",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _execute_action(self, action: str, kwargs: dict) -> str | list:
        if action == "localization_status":
            status = await self._svc.localization_status()
            self._store(action, json.dumps({"status": status["verdict"], **status}))
            return _format_status(status)
        return await self._relocalize(kwargs)

    async def _relocalize(self, kwargs: dict) -> str:
        method = kwargs.get("method", "auto")
        if method == "from_location":
            name = kwargs.get("name", "")
            if not name:
                return "Erro: relocalize com method='from_location' requer name."
            loc = self._lm.get(name)
            if loc is None:
                return f"Lugar '{name}' não encontrado."
            result = await self._svc.relocalize(
                method="from_pose", x=loc["x"], y=loc["y"], yaw_deg=loc.get("yaw_deg", 0.0))
        else:
            result = await self._svc.relocalize(method=method)
        self._store("relocalize", json.dumps(result))

        if result["status"] == "ok":
            tried = ", ".join(f"{a['method']} → {_pct(a['adherence_pct'])}" for a in result["attempts"])
            return f"Relocalizado ({tried}).\n{_format_status(result['localization'])}"
        return (  # o error do Relocalizer já traz a aderência de cada método
            f"Erro: {result['error']}.\n{_format_status(result['localization'])}\n"
            "Pare e informe o usuário com esses números — não tente navegar."
        )


def _format_status(status: dict) -> str:
    pose = status.get("pose")
    pose_str = (f"({pose['x']:.2f}, {pose['y']:.2f}, {pose['yaw_deg']:.0f}°)"
                if pose else "desconhecida")
    std = status.get("amcl_std")
    std_str = (f" Incerteza do AMCL (só informativa, não detecta pose errada): "
               f"x {std['x_m']:.2f} m, y {std['y_m']:.2f} m, yaw {std['yaw_deg']:.0f}°."
               if std else "")
    if status["verdict"] == "ok":
        return (f"Localização ok: aderência do laser ao mapa {_pct(status['adherence_pct'])} "
                f"({status['n_scans']} scans). Pose estimada {pose_str}.{std_str}")
    return (f"Localização degradada: {status['reason']}. Pose estimada {pose_str}.{std_str} "
            "Movimento da base bloqueado até relocalizar "
            "(spot_localization, action='relocalize').")


def _pct(value: float | None) -> str:
    return "sem medição" if value is None else f"{value:.0f}%"
