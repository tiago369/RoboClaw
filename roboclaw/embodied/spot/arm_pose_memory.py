"""
arm_pose_memory.py
===================
Poses do end-effector nomeadas (x, y, z, roll/pitch/yaw), no frame 'body'.

Persiste em JSON em ~/.roboclaw/arm_poses.json. Usado pelo spot_arm tool
para que o agente salve e revisite configurações específicas do braço por
nome — análogo a LocationMemory, mas para a pose do braço (6 graus de
liberdade num frame local do robô) em vez da posição da base (2D no frame
map usado para navegação).

Exemplo:
    pm = ArmPoseMemory()
    pm.save("pose de entrega", x=0.6, y=0.0, z=0.4, pitch_deg=20.0)
    pose = pm.get("entrega")   # busca parcial case-insensitive
"""
from __future__ import annotations

import json
import pathlib
import time

_DEFAULT_PATH = pathlib.Path("~/.roboclaw/arm_poses.json").expanduser()


class ArmPoseMemory:
    """Armazena e recupera poses do braço nomeadas (x, y, z, roll/pitch/yaw_deg)."""

    def __init__(self, path: str | pathlib.Path = _DEFAULT_PATH) -> None:
        self._path = pathlib.Path(path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        self._load()

    def save(
        self,
        name: str,
        x: float,
        y: float,
        z: float,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        frame_id: str = "body",
        description: str = "",
    ) -> None:
        key = name.lower().strip()
        self._data[key] = {
            "name": name,
            "x": float(x), "y": float(y), "z": float(z),
            "roll_deg": float(roll_deg), "pitch_deg": float(pitch_deg), "yaw_deg": float(yaw_deg),
            "frame_id": frame_id,
            "description": description,
            "saved_at": time.time(),
        }
        self._persist()

    def get(self, name: str) -> dict | None:
        """Busca uma pose por nome (parcial, case-insensitive)."""
        key = name.lower().strip()
        if key in self._data:
            return self._data[key]
        for k, v in self._data.items():
            if key in k or k in key:
                return v
        return None

    def delete(self, name: str) -> bool:
        key = name.lower().strip()
        if key in self._data:
            del self._data[key]
            self._persist()
            return True
        return False

    def list_all(self) -> list[dict]:
        return sorted(self._data.values(), key=lambda v: v.get("saved_at", 0))

    def _load(self) -> None:
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def _persist(self) -> None:
        self._path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
