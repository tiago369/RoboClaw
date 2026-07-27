"""
skill_library.py
=================
Armazena skills nomeadas e reutilizáveis compostas de ações primitivas já
existentes (spot_base, spot_arm, spot_perception, spot_location).

Uma skill é apenas uma sequência ordenada de passos {tool, action, kwargs} —
sem código livre, sem execução arbitrária. Isso mantém o vocabulário de
skills aberto (o agente pode nomear e reusar uma composição nova sem
alteração de código) e ao mesmo tempo limitado ao conjunto de ações já
validadas por cada tool (ver skill_tool.py para a validação semântica).

Persiste em JSON em ~/.roboclaw/spot_skills.json, mesmo padrão de
location_memory.py.
"""
from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass, field

_DEFAULT_PATH = pathlib.Path("~/.roboclaw/spot_skills.json").expanduser()


@dataclass
class SkillStep:
    """Um passo de uma skill: uma chamada a uma ação já existente de um tool."""

    tool: str
    action: str
    kwargs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"tool": self.tool, "action": self.action, "kwargs": self.kwargs}

    @classmethod
    def from_dict(cls, data: dict) -> "SkillStep":
        return cls(tool=data["tool"], action=data["action"], kwargs=data.get("kwargs", {}))


class SkillLibrary:
    """Armazena e recupera skills nomeadas (sequências de SkillStep)."""

    def __init__(self, path: str | pathlib.Path = _DEFAULT_PATH) -> None:
        self._path = pathlib.Path(path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        self._load()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def save(self, name: str, steps: list[SkillStep], description: str = "") -> None:
        """Salva ou substitui uma skill nomeada."""
        key = name.lower().strip()
        self._data[key] = {
            "name": name,
            "description": description,
            "steps": [s.to_dict() for s in steps],
            "saved_at": time.time(),
        }
        self._persist()

    def get(self, name: str) -> dict | None:
        """Busca uma skill por nome exato (case-insensitive). None se não encontrada."""
        return self._data.get(name.lower().strip())

    def delete(self, name: str) -> bool:
        key = name.lower().strip()
        if key in self._data:
            del self._data[key]
            self._persist()
            return True
        return False

    def list_all(self) -> list[dict]:
        return sorted(self._data.values(), key=lambda v: v.get("saved_at", 0))

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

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
