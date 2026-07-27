"""
location_staleness.py
======================
Política de "idade máxima de confiança" para lugares nomeados salvos em
LocationMemory.

Um lugar salvo é uma afirmação congelada no tempo ("a mesa da cozinha está
em (x, y)") — nada garante que o ambiente continua do jeito que estava
quando foi salvo. Em vez de assumir validade eterna, StalenessPolicy marca
um lugar como "stale" (não verificado recentemente) depois de
`max_age_hours`, para que o agente seja lembrado — mecanicamente, não só
por instrução de prompt — de confirmar visualmente antes de confiar no que
espera encontrar lá.

Configurado via o bloco "spot.location_staleness" de spot_manifest.json.
Desabilitado por padrão — comportamento idêntico a antes deste mecanismo
existir, mesmo padrão de opt-in silencioso de optitrack.py/safety_guard.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class StalenessPolicy:
    """Idade máxima (em horas) que um lugar salvo é considerado confiável
    sem reconfirmação."""

    enabled: bool = False
    max_age_hours: float = 24.0

    @property
    def ready(self) -> bool:
        return self.enabled and self.max_age_hours > 0

    def is_stale(self, last_verified_at: float) -> bool:
        """True se `last_verified_at` (epoch seconds) já passou do prazo de
        confiança. Sempre False se a política não está `ready` — nada
        configurado, nada é marcado como stale."""
        if not self.ready:
            return False
        age_hours = (time.time() - last_verified_at) / 3600.0
        return age_hours > self.max_age_hours
