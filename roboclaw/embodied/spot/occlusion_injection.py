"""
occlusion_injection.py

Injeção de falha do Cenário 5a (Manipulation Recovery), fault `occluded`:
simula um oclusor sobre o objeto removendo uma faixa fixa da nuvem
segmentada antes do GraspGen — o grasp é planejado com a visão parcial do
objeto, como atrás de um oclusor físico, de forma reproduzível (sem o
operador posicionar nada).

Disparo por arquivo, fora do RoboClaw, igual ao grasp_offset_injection: o
injetor do lado da coleta (data_colection_ws/scripts/inject_occlusion.py)
escreve TRIGGER_PATH antes do trial; o próximo segment_object que acha o
objeto consome o arquivo (renomeado para *.consumed-<ts>) e mascara a nuvem.
Só essa segmentação é mascarada: a retentativa (do pipeline ou do agente)
segmenta de novo, limpa, então a recuperação é possível.

A máscara vai no resultado do segment_object como `injected_occlusion`, que
vira env_state do episódio. As mensagens que o agente lê (os passos do
full_grasp_pipeline, o resumo do segment_object) só mostram o número de
pontos: o agente não pode saber da falha induzida.

Formato do arquivo:
    {"trial": 12, "keep_fraction": 0.5, "axis": "x", "side": "low"}
Mantém a fração keep_fraction dos pontos do lado `side` ("low" = valores
menores de `axis`) e descarta o resto. No frame óptico da câmera da mão
(hand_color_image_sensor: x para a direita na imagem, y para baixo, z para
frente), axis x / side low = só a metade esquerda do objeto fica visível.
"""

from __future__ import annotations

import array
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TRIGGER_PATH = Path.home() / ".roboclaw" / "occlusion_injection.json"
AXES = ("x", "y", "z")
SIDES = ("low", "high")
# Menos pontos que isso e o GraspGen não gera nada: a falha deixaria de ser
# "grasp com visão parcial" e viraria "objeto não encontrado".
MIN_KEPT_POINTS = 50


@dataclass
class Occlusion:
    keep_fraction: float
    axis: str
    side: str
    trial: int | None

    def apply(self, cloud: Any) -> tuple[Any, dict]:
        """Cópia da PointCloud2 só com a faixa visível, mais o registro da máscara."""
        n = cloud.width * cloud.height
        step = cloud.point_step
        field = next((f for f in cloud.fields if f.name == self.axis), None)
        if field is None or n == 0:
            raise ValueError(f"PointCloud2 sem o campo {self.axis!r} (ou vazia)")
        rows = np.frombuffer(bytes(cloud.data), dtype=np.uint8)[: n * step].reshape(n, step)
        dtype = ">f4" if cloud.is_bigendian else "<f4"
        values = rows[:, field.offset:field.offset + 4].copy().view(dtype).ravel()
        finite = np.flatnonzero(np.isfinite(values))
        # Nunca falha depois de consumir o gatilho (trial S5a 38, 2026-10-15: nuvem de 84
        # pontos, metade = 42 < mínimo, o ValueError virou erro do pipeline em vez de
        # grasp com visão parcial): mantém pelo menos MIN_KEPT_POINTS e, se a nuvem nem
        # tem isso, segue sem máscara -- registrado como skipped.
        n_keep = max(int(round(len(finite) * self.keep_fraction)), MIN_KEPT_POINTS)
        record = {
            "trial": self.trial,
            "keep_fraction": self.keep_fraction,
            "axis": self.axis,
            "side": self.side,
            "frame_id": cloud.header.frame_id,
            "points_before": int(n),
        }
        if n_keep >= len(finite):
            return cloud, {**record, "skipped": f"nuvem com {len(finite)} pontos válidos", "points_after": int(n)}
        order = finite[np.argsort(values[finite], kind="stable")]
        if self.side == "high":
            order = order[::-1]
        keep_idx = np.sort(order[:n_keep])
        cut = float(values[order[n_keep - 1]])

        masked = copy.deepcopy(cloud)
        kept = rows[keep_idx]
        masked.height = 1
        masked.width = int(kept.shape[0])
        masked.row_step = step * masked.width
        masked.is_dense = True
        masked.data = array.array("B", kept.tobytes())
        return masked, {**record, "cut_m": round(cut, 4), "points_after": masked.width}


class OcclusionInjector:
    def __init__(self, trigger_path: Path = TRIGGER_PATH) -> None:
        self._trigger_path = trigger_path

    def take(self) -> Occlusion | None:
        """Consome o gatilho pendente, se houver. Arquivo inválido levanta erro:
        um trial com injeção malformada não deve rodar como se não houvesse."""
        if not self._trigger_path.exists():
            return None
        data = json.loads(self._trigger_path.read_text())
        keep = float(data.get("keep_fraction", 0.5))
        axis = data.get("axis", "x")
        side = data.get("side", "low")
        if not 0.0 < keep < 1.0:
            raise ValueError(f"{self._trigger_path}: keep_fraction {keep} fora de (0, 1)")
        if axis not in AXES or side not in SIDES:
            raise ValueError(f"{self._trigger_path}: axis {axis!r}/side {side!r} inválidos")
        self._trigger_path.rename(
            self._trigger_path.with_name(f"{self._trigger_path.name}.consumed-{time.strftime('%Y%m%d-%H%M%S')}")
        )
        return Occlusion(keep_fraction=keep, axis=axis, side=side, trial=data.get("trial"))
