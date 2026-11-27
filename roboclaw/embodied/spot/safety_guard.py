"""
safety_guard.py
================
Geofence de navegação — um "formal execution guarantee" mínimo: um limite
retangular (no frame map) que nenhum comando de navegação pode ultrapassar,
verificado em código antes de qualquer comando ser enviado ao Nav2.

Diferente de instruções de segurança no system prompt (que um jailbreak ou
uma alucinação do LLM pode simplesmente ignorar), este check roda em
SpotService.navigate_to_pose() — a última camada antes do robô realmente se
mover — então vale para *qualquer* chamador (spot_base, spot_location,
composições de spot_skill, ou qualquer código futuro), não apenas para
chamadas que passam pela ferramenta certa.

Configurado via o bloco "spot.safety" de spot_manifest.json. Limites zerados
(o default) deixam `ready` False e o check sempre aprova — comportamento
idêntico a antes deste mecanismo existir, mesmo padrão de opt-in silencioso
usado por optitrack.py.

Cobertura: originalmente só navigate_to_pose (alvo absoluto) era checado —
os movimentos relativos da base (move_forward/backward/left/right) não
tinham nenhuma noção de posição absoluta para checar contra o geofence.
`project_local_displacement` fecha essa lacuna: dado o pose atual do robô
(lido via TF map → body, ver SpotService.get_current_pose) e um deslocamento no
referencial do robô (vx=frente/trás, vy=esquerda/direita), projeta a
posição final no frame map, para SpotService._move_linear checar antes de
publicar qualquer comando de velocidade.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def project_local_displacement(
    x: float, y: float, yaw_deg: float, vx: float, vy: float,
) -> tuple[float, float]:
    """Projeta a posição no frame map após um deslocamento (vx, vy) no
    referencial do robô (vx=+frente/-trás, vy=+esquerda/-direita), dado o
    pose atual (x, y, yaw_deg). Rotação 2D padrão pelo yaw atual. Pura —
    não depende de ROS2 nem de estado do SpotService."""
    yaw_rad = math.radians(yaw_deg)
    proj_x = x + vx * math.cos(yaw_rad) - vy * math.sin(yaw_rad)
    proj_y = y + vx * math.sin(yaw_rad) + vy * math.cos(yaw_rad)
    return proj_x, proj_y


@dataclass
class SafetyBounds:
    """Geofence retangular axis-aligned no frame `frame_id`."""

    enabled: bool = False
    frame_id: str = "map"
    min_x: float = 0.0
    max_x: float = 0.0
    min_y: float = 0.0
    max_y: float = 0.0

    @property
    def ready(self) -> bool:
        """False se desabilitado ou se os limites não formam uma caixa válida
        (min >= max) — uma configuração malformada nunca deve bloquear
        navegação por acidente, apenas deixar de proteger."""
        return self.enabled and self.max_x > self.min_x and self.max_y > self.min_y

    def check(self, x: float, y: float) -> tuple[bool, str]:
        """Verifica se (x, y) está dentro do geofence.

        Retorna (True, "") se dentro dos limites ou se o guard não está
        `ready` (nada configurado = nada bloqueado). Retorna (False, motivo)
        se fora — limites são inclusivos nas bordas.
        """
        if not self.ready:
            return True, ""
        if not (self.min_x <= x <= self.max_x):
            return False, (
                f"x={x:.2f} fora do geofence [{self.min_x:.2f}, {self.max_x:.2f}] "
                f"no frame '{self.frame_id}'"
            )
        if not (self.min_y <= y <= self.max_y):
            return False, (
                f"y={y:.2f} fora do geofence [{self.min_y:.2f}, {self.max_y:.2f}] "
                f"no frame '{self.frame_id}'"
            )
        return True, ""
