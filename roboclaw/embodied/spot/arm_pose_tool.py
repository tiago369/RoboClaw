"""
arm_pose_tool.py
=================
ArmPoseActions — deslocamento/rotação relativa do end-effector, pose
absoluta e memória de poses do braço, para SpotArmTool (tools.py).

Extraído de SpotArmTool para manter tools.py abaixo do limite de 1000 linhas
do projeto. Colabora com uma instância de SpotArmTool (`tool`) para
`tool._svc` (SpotService) e `tool._store` (registro em memória episódica) —
mesmo padrão de colaboração interna usado por ArmPoseController em
service.py/arm_pose_control.py.
"""
from __future__ import annotations

import json
from typing import Any

_DIRECTION_DELTAS = {
    "forward":  (+1,  0,  0),
    "backward": (-1,  0,  0),
    "left":     ( 0, +1,  0),
    "right":    ( 0, -1,  0),
    "up":       ( 0,  0, +1),
    "down":     ( 0,  0, -1),
}


def _parse(result_json: str) -> dict:
    try:
        return json.loads(result_json)
    except (json.JSONDecodeError, TypeError):
        return {}


class ArmPoseActions:
    """Ações de pose do braço do spot_arm tool: nudges relativos, rotação do
    end-effector, pose absoluta e memória de poses nomeadas."""

    def __init__(self, tool: Any, arm_pose_memory: Any) -> None:
        self._tool = tool
        self._pm = arm_pose_memory

    @property
    def _svc(self) -> Any:
        return self._tool._svc

    async def dispatch(self, action: str, kwargs: dict) -> str | None:
        """Executa `action` se pertencer a este grupo; retorna None caso
        contrário, para que SpotArmTool trate as demais ações."""
        if action == "get_arm_pose":
            return await self._get_pose()
        if action == "save_arm_pose":
            return await self._save_pose(kwargs)
        if action == "go_to_arm_pose":
            return await self._go_to_named_pose(kwargs)
        if action == "list_arm_poses":
            return self._list_poses()
        if action == "delete_arm_pose":
            return self._delete_pose(kwargs)

        if action.startswith("move_arm_"):
            return await self._move_relative(action, kwargs)
        if action in ("rotate_ee_roll", "rotate_ee_pitch", "rotate_ee_yaw"):
            return await self._rotate_relative(action, kwargs)
        if action == "arm_go_to_pose":
            return await self._go_to_absolute_pose(kwargs)
        if action == "move_to_observe":
            return await self._go_to_observe(kwargs)

        return None

    # ------------------------------------------------------------------
    # Deslocamento/rotação relativa e pose absoluta
    # ------------------------------------------------------------------

    async def _move_relative(self, action: str, kwargs: dict) -> str:
        direction = action.removeprefix("move_arm_")
        dx, dy, dz = _DIRECTION_DELTAS[direction]
        step = kwargs.get("step_m", 0.05)
        result = await self._svc.arm_move_cartesian(dx=dx * step, dy=dy * step, dz=dz * step)
        return self._finish(action, result)

    async def _rotate_relative(self, action: str, kwargs: dict) -> str:
        angle = kwargs.get("angle_deg", 15.0)
        axis = action.removeprefix("rotate_ee_")
        result = await self._svc.arm_rotate_ee(**{f"d{axis}_deg": angle})
        return self._finish(action, result)

    async def _go_to_absolute_pose(self, kwargs: dict) -> str:
        if "x" not in kwargs or "y" not in kwargs or "z" not in kwargs:
            return "Erro: arm_go_to_pose requer x, y e z."
        result = await self._svc.arm_go_to_pose(
            x=kwargs["x"], y=kwargs["y"], z=kwargs["z"],
            roll_deg=kwargs.get("roll_deg", 0.0),
            pitch_deg=kwargs.get("pitch_deg", 0.0),
            yaw_deg=kwargs.get("yaw_deg", 0.0),
        )
        return self._finish("arm_go_to_pose", result)

    async def _go_to_observe(self, kwargs: dict) -> str:
        """move_to_observe com pose por superfície: usa a pose salva
        'observe_<surface>' (calibrada na mesa/gaveta/chão real via
        save_arm_pose) quando existir; senão cai na pose default de
        ArmPoseController.move_to_observe (que já ajusta o pitch para
        surface='floor')."""
        surface = kwargs.get("surface", "table")
        pose_name = f"observe_{surface}"
        pose = self._pm.get(pose_name)

        if pose is None:
            result = await self._svc.move_arm_to_observe(surface=surface)
            self._tool._store("move_to_observe", result, {"surface": surface, "pose_name": None})
            data = _parse(result)
            if data.get("status") != "ok":
                return f"Erro em move_to_observe: {data.get('error', 'desconhecido')}"
            return (
                f"Braço em pose de observação padrão (nenhuma pose salva para "
                f"'{pose_name}' — use save_arm_pose para calibrar uma). Câmera "
                f"posicionada para segmentação."
            )

        result = await self._svc.arm_go_to_pose(
            x=pose["x"], y=pose["y"], z=pose["z"],
            roll_deg=pose.get("roll_deg", 0.0),
            pitch_deg=pose.get("pitch_deg", 0.0),
            yaw_deg=pose.get("yaw_deg", 0.0),
            frame_id=pose.get("frame_id", "body"),
        )
        self._tool._store("move_to_observe", result, {"surface": surface, "pose_name": pose_name})
        data = _parse(result)
        if data.get("status") != "ok":
            return f"Erro em move_to_observe ({surface}): {data.get('error', 'desconhecido')}"
        return f"Braço em pose de observação ({surface}). Câmera posicionada para segmentação."

    def _finish(self, action: str, result_json: str) -> str:
        self._tool._store(action, result_json)
        data = _parse(result_json)
        if data.get("status") != "ok":
            return f"Erro em {action}: {data.get('error', 'desconhecido')}"
        p = data.get("position", {})
        return (
            f"Braço movido ({action}). Nova posição do end-effector: "
            f"({p.get('x', 0):.3f}, {p.get('y', 0):.3f}, {p.get('z', 0):.3f})."
        )

    # ------------------------------------------------------------------
    # Leitura e memória de poses
    # ------------------------------------------------------------------

    async def _get_pose(self) -> str:
        pose = await self._svc.get_arm_pose()
        if pose is None:
            return (
                "Pose atual do braço indisponível (TF 'body'->'hand' não "
                "publicando ainda — verifique se o driver do Spot está ativo)."
            )
        return (
            f"Pose atual do braço (frame '{pose['frame_id']}'): "
            f"posição ({pose['x']:.3f}, {pose['y']:.3f}, {pose['z']:.3f}), "
            f"orientação (roll={pose['roll_deg']:.1f}°, pitch={pose['pitch_deg']:.1f}°, "
            f"yaw={pose['yaw_deg']:.1f}°)."
        )

    async def _save_pose(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: save_arm_pose requer um name."
        pose = await self._svc.get_arm_pose()
        if pose is None:
            return "Não foi possível obter a pose atual do braço para salvar (TF indisponível)."
        self._pm.save(
            name=name, x=pose["x"], y=pose["y"], z=pose["z"],
            roll_deg=pose["roll_deg"], pitch_deg=pose["pitch_deg"], yaw_deg=pose["yaw_deg"],
            frame_id=pose["frame_id"], description=kwargs.get("description", ""),
        )
        return (
            f"Pose do braço salva como '{name}': "
            f"({pose['x']:.3f}, {pose['y']:.3f}, {pose['z']:.3f}), "
            f"roll={pose['roll_deg']:.1f}° pitch={pose['pitch_deg']:.1f}° yaw={pose['yaw_deg']:.1f}°."
        )

    async def _go_to_named_pose(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: go_to_arm_pose requer um name."
        pose = self._pm.get(name)
        if pose is None:
            known = [v["name"] for v in self._pm.list_all()]
            known_str = ", ".join(f"'{n}'" for n in known) if known else "nenhuma"
            return (
                f"Pose '{name}' não encontrada na memória. "
                f"Poses conhecidas: {known_str}. Use save_arm_pose para registrar primeiro."
            )
        result = await self._svc.arm_go_to_pose(
            x=pose["x"], y=pose["y"], z=pose["z"],
            roll_deg=pose.get("roll_deg", 0.0),
            pitch_deg=pose.get("pitch_deg", 0.0),
            yaw_deg=pose.get("yaw_deg", 0.0),
            frame_id=pose.get("frame_id", "body"),
        )
        self._tool._store("go_to_arm_pose", result, {"pose_name": name})
        data = _parse(result)
        if data.get("status") == "ok":
            return f"Braço movido para a pose '{pose['name']}'."
        return f"Erro ao mover para a pose '{name}': {data.get('error', 'desconhecido')}"

    def _list_poses(self) -> str:
        poses = self._pm.list_all()
        if not poses:
            return "Nenhuma pose de braço salva ainda. Use save_arm_pose para registrar uma."
        lines = ["Poses de braço conhecidas:"]
        for p in poses:
            desc = f" — {p['description']}" if p.get("description") else ""
            lines.append(
                f"  • '{p['name']}': ({p['x']:.3f}, {p['y']:.3f}, {p['z']:.3f}), "
                f"roll={p.get('roll_deg', 0):.1f}° pitch={p.get('pitch_deg', 0):.1f}° "
                f"yaw={p.get('yaw_deg', 0):.1f}°{desc}"
            )
        return "\n".join(lines)

    def _delete_pose(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: delete_arm_pose requer um name."
        if self._pm.delete(name):
            return f"Pose '{name}' removida da memória."
        return f"Pose '{name}' não encontrada."
