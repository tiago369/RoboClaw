"""
location_tool.py
=================
SpotLocationTool — lugares nomeados e navegação por nome (Grupo 4 do
grasp_pipeline). Extraído de tools.py para manter os módulos de tool
abaixo do limite de 1000 linhas do projeto (mesmo motivo da extração de
ArmPoseActions para arm_pose_tool.py e de SpotTool para spot_tool_base.py).
"""
from __future__ import annotations

import json
import math
from typing import Any

from roboclaw.embodied.spot.spot_tool_base import SpotTool


def _parse(result_json: str) -> dict:
    try:
        return json.loads(result_json)
    except (json.JSONDecodeError, TypeError):
        return {}


# Comparar a foto de referência com a câmera só faz sentido estando no
# lugar — de longe o enquadramento é outro e toda cena parece "mudada"
# (trials 4 e 41).
_SCENE_CHECK_MAX_DIST_M = 1.0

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
    a foto de referência salva em save_current_as para dar
    um sinal visual de verdade sobre mudança de cena, não só uma estimativa
    baseada em tempo decorrido.

    Ações:
      save_location     — salva (x, y, yaw_deg) com um nome descritivo
      go_to_location    — navega até um lugar salvo pelo nome
      list_locations    — lista todos os lugares conhecidos
      save_current_as   — salva posição atual do robô com um nome (com foto de referência, se a câmera estiver disponível)
      delete_location   — remove um lugar da memória
      confirm_location  — reconfirma um lugar como atual (reseta a idade; só grava foto se o lugar ainda não tiver uma)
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
            "Só chame go_to_location quando o comando pedir explicitamente "
            "para ir até/navegar para um lugar — uma pergunta sobre o que "
            "está visível agora ('o que tem na mesa') é percepção "
            "(spot_perception/describe_scene), não navegação, mesmo que "
            "exista um lugar salvo com nome parecido. Se o nome dado casar "
            "com mais de um lugar salvo (ex: 'table' vs. 'Table A'/'Table "
            "B'/'Table C'), go_to_location recusa e lista os candidatos — "
            "pergunte ao usuário qual ele quer dizer, não escolha sozinho. "
            "Ao chegar, go_to_location já devolve a foto de referência do "
            "lugar e a câmera atual para você comparar — julgue se a cena "
            "mudou. check_scene refaz essa comparação, mas só funciona com o "
            "robô a até 1 m do lugar salvo. Se o lugar não tiver foto de "
            "referência, use spot_perception(action='verify_scene') — só com "
            "o parâmetro action. confirm_location só zera a idade de um lugar "
            "desatualizado depois que você checou que a cena bate — não é "
            "preciso chamá-lo a cada chegada, e ele não troca a foto de "
            "referência (para isso, save_current_as no local)."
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
            ambiguous = self._lm.find_matches(name)
            if len(ambiguous) > 1:
                names = ", ".join(f"'{v['name']}'" for v in ambiguous)
                return (
                    f"'{name}' corresponde a mais de um lugar salvo: {names}. "
                    f"Pergunte ao usuário qual ele quer dizer antes de navegar — "
                    f"não escolha um sozinho — e chame go_to_location de novo "
                    f"com o nome exato."
                )
            known = [v["name"] for v in self._lm.list_all()]
            known_str = ", ".join(f"'{n}'" for n in known) if known else "nenhum"
            return (
                f"Lugar '{name}' não encontrado na memória. "
                f"Lugares conhecidos: {known_str}. "
                f"Use save_location para registrar este lugar primeiro."
            )
        result = await self._navigate(
            x=loc["x"],
            y=loc["y"],
            yaw_deg=loc.get("yaw_deg", 0.0),
            frame_id=loc.get("frame_id", "map"),
        )
        data = _parse(result)
        self._store("go_to_location", result, {"location_name": name})
        if data.get("status") != "ok":
            return f"Erro ao navegar para '{name}': {data.get('error', 'desconhecido')}"

        arrived = f"Cheguei em '{loc['name']}' ({loc['x']:.2f}, {loc['y']:.2f})." + self._nav_retry_note(data)
        if self._is_stale(loc):
            self._svc.pending_scene_verification = loc["name"]
            arrived += (
                f"\n\nAviso: este lugar não é reconfirmado há mais de "
                f"{self._staleness.max_age_hours:.0f}h — o ambiente pode ter mudado. "
                f"Só se a cena bater com a referência, chame "
                f"confirm_location(name='{loc['name']}') para zerar a idade do lugar."
            )
        if not loc.get("reference_image_b64"):
            return arrived + await self._arrival_handoff() + (
                f"\n\nEste lugar não tem foto de referência. Para checar se a "
                f"cena ainda é a esperada, chame spot_perception(action='verify_scene') "
                f"— só com o parâmetro action — e, se bater, "
                f"confirm_location(name='{loc['name']}')."
            )
        comparison = await self._scene_comparison(loc)
        handoff = await self._arrival_handoff()  # after the comparison: see _arrival_handoff
        if isinstance(comparison, str):
            return f"{arrived}\n\n{comparison}{handoff}"
        return [{"type": "text", "text": arrived + handoff}, *comparison]

    async def _arrival_handoff(self) -> str:
        """Navigation -> manipulation hand-off (S7, 2026-10-08): the base drove with the arm stowed/in carry, so the
        hand camera faces forward, not the workspace -- the agent then judged "object not visible" from that view and
        never grasped. Arriving with an empty gripper, bring the arm home (camera down on the workspace); called after
        the scene comparison, whose reference photos were taken in the driving pose. Holding an object (or unknown):
        leave the arm in carry -- an extra move can drop it."""
        if getattr(self._svc, "holding_object", False) is not False:
            return ""
        home = _parse(await self._svc.move_to_home())
        if home.get("status") == "ok":
            return ("\n\nBraço levado à home ao chegar: a câmera da mão agora olha a área de trabalho em frente "
                    "ao robô — para pegar algo aqui, chame spot_arm(full_grasp_pipeline) direto.")
        return (f"\n\nAviso: não consegui levar o braço à home ao chegar ({home.get('error', 'desconhecido')}); "
                "a câmera da mão pode não estar vendo a área de trabalho.")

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

        # Posição atual no frame map (TF map → body)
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
        if self._lm.mark_verified(name, reference_image_b64=self._svc.get_camera_jpeg_b64()):
            self._svc.pending_scene_verification = None
            return (f"Lugar '{name}' reconfirmado como atual (uma foto de referência "
                    "existente não é trocada — para isso, use save_current_as no local).")
        return f"Lugar '{name}' não encontrado."

    async def _check_scene(self, kwargs: dict) -> str | list:
        """Compara a foto de referência do lugar (salva em save_current_as,
        ou no primeiro confirm_location de um lugar sem foto) com a câmera atual — um sinal visual de
        verdade sobre mudança de cena, complementar ao aviso baseado em
        tempo do go_to_location (spot.location_staleness)."""
        name = kwargs.get("name", "")
        if not name:
            return "Erro: check_scene requer um name."
        loc = self._lm.get(name)
        if loc is None:
            return f"Lugar '{name}' não encontrado."
        if not loc.get("reference_image_b64"):
            return (
                f"Lugar '{name}' não tem foto de referência salva ainda. "
                "Use save_current_as ou confirm_location estando no local "
                "para capturar uma."
            )
        return await self._scene_comparison(loc)

    async def _scene_comparison(self, loc: dict) -> str | list:
        """Foto de referência + câmera atual para o LLM julgar mudança de
        cena. Recusa se o robô não estiver a até _SCENE_CHECK_MAX_DIST_M do
        pose salvo. Usado por check_scene e ao chegar em go_to_location."""
        pos = await self._get_current_position()
        if pos is None:
            return (
                f"Comparação de cena recusada: posição atual do robô "
                f"desconhecida, não dá para garantir que ele está em '{loc['name']}'."
            )
        dist = math.hypot(pos["x"] - loc["x"], pos["y"] - loc["y"])
        if dist > _SCENE_CHECK_MAX_DIST_M:
            return (
                f"Comparação de cena recusada: o robô está a {dist:.1f} m de "
                f"'{loc['name']}' (limite {_SCENE_CHECK_MAX_DIST_M:.0f} m). De longe "
                f"a câmera enquadra outra coisa e a cena sempre parece mudada — "
                f"vá até o lugar com go_to_location antes de comparar."
            )

        reference = loc["reference_image_b64"]
        current = self._svc.get_camera_jpeg_b64()
        if not current:
            return (
                f"Não foi possível capturar a câmera atual para comparar com "
                f"a referência de '{loc['name']}' — sem frame disponível agora."
            )

        self._svc.pending_scene_verification = None
        return [
            {"type": "text", "text": (
                f"Duas imagens do lugar '{loc['name']}': a primeira é a foto de "
                "referência salva anteriormente; a segunda é a câmera agora. "
                "Compare visualmente e julgue se a cena mudou de forma "
                "relevante (objetos removidos/adicionados/movidos, layout "
                "diferente) — não apenas diferenças triviais de iluminação ou "
                "ângulo. Se mudou, diga ao usuário o que mudou. Depois "
                "continue o pedido do usuário — se ainda houver passos (ex.: "
                "outro destino), execute-os."
            )},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{reference}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{current}"}},
        ]

    async def _get_current_position(self) -> dict | None:
        """Posição atual do robô no frame map — delega a SpotService.get_current_pose(),
        que também é usado pelo geofence de segurança para checar
        movimentos relativos (não duplica mais a leitura de odom aqui)."""
        return await self._svc.get_current_pose()
