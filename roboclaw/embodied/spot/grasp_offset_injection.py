"""
grasp_offset_injection.py

Injeção de falha do Cenário 5a (Manipulation Recovery): desloca a pose de
grasp comandada de uma única execução, para o grasp sair na borda do objeto
(ou no ar) de forma reproduzível — a mesma injeção nas duas metades de cada
par (verificação OptiTrack desligada/ligada).

Disparo por arquivo, fora do RoboClaw: o injetor do lado da coleta
(data_colection_ws/scripts/inject_grasp_offset.py) escreve TRIGGER_PATH antes
do trial; o próximo execute_grasp que fecha o gripper consome o arquivo
(renomeado para *.consumed-<ts>, que fica como registro) e aplica o offset.
Só essa execução é deslocada: a retentativa (do pipeline com OptiTrack, ou do
agente) sai limpa, então a recuperação é possível.

O offset vai no resultado do execute_grasp como `injected_offset` (com a pose
efetivamente comandada), que vira env_state do episódio — o trial_logger mede
E_pos/E_rot contra essa pose, não contra a planejada. As mensagens que o agente
lê não o mencionam: o agente não pode saber da falha induzida.

Formato do arquivo:
    {"trial": 12, "frame": "hand", "offset_m": [0.0, 0.02, 0.0]}
frame "hand": eixos do gripper na pose alvo (x = aproximação, y = lateral,
z = para cima da mão); "body": eixos do corpo do Spot.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRIGGER_PATH = Path.home() / ".roboclaw" / "grasp_offset_injection.json"
FRAMES = ("hand", "body")


@dataclass
class GraspOffset:
    offset_m: tuple[float, float, float]
    frame: str
    trial: int | None

    def apply(self, target_pose: Any) -> Any:
        """Cópia da PoseStamped alvo (frame body) com o offset somado à posição."""
        commanded = copy.deepcopy(target_pose)
        p, q = commanded.pose.position, commanded.pose.orientation
        offset = self.offset_m
        if self.frame == "hand":
            from scipy.spatial.transform import Rotation as ScipyRotation

            offset = ScipyRotation.from_quat([q.x, q.y, q.z, q.w]).apply(offset)
        p.x += float(offset[0])
        p.y += float(offset[1])
        p.z += float(offset[2])
        return commanded

    def record(self, commanded: Any) -> dict:
        p, q = commanded.pose.position, commanded.pose.orientation
        return {
            "trial": self.trial,
            "frame": self.frame,
            "offset_m": list(self.offset_m),
            "commanded_pose": {
                "frame_id": commanded.header.frame_id,
                "position": {"x": p.x, "y": p.y, "z": p.z},
                "orientation": {"x": q.x, "y": q.y, "z": q.z, "w": q.w},
            },
        }


class GraspOffsetInjector:
    def __init__(self, trigger_path: Path = TRIGGER_PATH) -> None:
        self._trigger_path = trigger_path

    def take(self) -> GraspOffset | None:
        """Consome o gatilho pendente, se houver. Arquivo inválido levanta erro:
        um trial com injeção malformada não deve rodar como se não houvesse."""
        if not self._trigger_path.exists():
            return None
        data = json.loads(self._trigger_path.read_text())
        frame = data.get("frame", "hand")
        if frame not in FRAMES:
            raise ValueError(f"{self._trigger_path}: frame {frame!r} não é um de {FRAMES}")
        offset = tuple(float(v) for v in data["offset_m"])
        if len(offset) != 3:
            raise ValueError(f"{self._trigger_path}: offset_m precisa de 3 valores")
        self._trigger_path.rename(
            self._trigger_path.with_name(f"{self._trigger_path.name}.consumed-{time.strftime('%Y%m%d-%H%M%S')}")
        )
        return GraspOffset(offset_m=offset, frame=frame, trial=data.get("trial"))
