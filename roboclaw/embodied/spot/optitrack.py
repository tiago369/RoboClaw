"""
optitrack.py
============
Verificação de grasp via marcadores OptiTrack publicados no /tf.

Os frames (gripper e objeto) vêm de rigid bodies do OptiTrack publicados na
árvore tf por uma ponte externa (mocap4r2, natnet_ros2, vrpn_client_ros,
etc.) — o RoboClaw não assume qual pacote publica, apenas consulta os
frames pelo nome configurado em spot_manifest.json (bloco "spot.optitrack"),
já que os nomes dependem de como os rigid bodies foram criados no Motive e
ainda não estão fixados no rig do usuário.

Estratégia de verificação: co-movimento rígido. Dois corpos rígidos
realmente presos um ao outro (gripper segurando o objeto) mantêm uma
translação relativa praticamente constante mesmo quando um deles se move.
Por isso: captura a translação gripper→objeto antes de um movimento de
carry (lift), captura de novo depois, e verifica se o drift ficou dentro
da tolerância. Se o objeto não seguiu o gripper (ficou na mesa, escorregou,
ou nunca foi seguro), o drift será aproximadamente a distância que o
gripper se moveu.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

Vector3 = tuple[float, float, float]


@dataclass
class OptiTrackConfig:
    """Configuração de verificação de grasp via OptiTrack.

    Carregada do bloco "spot.optitrack" de spot_manifest.json. Frames em
    branco (rig ainda não finalizado) deixam `ready` False, e a verificação
    é pulada silenciosamente pelo pipeline — comportamento idêntico a antes
    do OptiTrack existir.

    `base_frame` é reservado para uso futuro (localização do Spot a partir
    do marcador da base) e não é consumido pela verificação de grasp atual.
    """

    enabled: bool = False
    gripper_frame: str = ""
    object_frame: str = ""
    # Vários objetos rastreados (Cenário 5a, 2026-10-15: caixa branca e tubo azul):
    # palavra do nome do objeto -> frame. O primeiro termo contido no nome pedido
    # vence; sem casamento, cai em object_frame.
    object_frames: dict[str, str] = field(default_factory=dict)
    base_frame: str = ""
    position_tolerance_m: float = 0.03
    lookup_timeout_s: float = 2.0
    settle_time_s: float = 1.0
    max_pipeline_retries: int = 2

    @property
    def ready(self) -> bool:
        return self.enabled and bool(self.gripper_frame) and bool(self.object_frame or self.object_frames)

    def frame_for(self, object_name: str | None) -> str:
        """Frame OptiTrack do objeto pedido (object_frames por termo do nome, senão object_frame)."""
        name = (object_name or "").lower()
        for term, frame in self.object_frames.items():
            if term.lower() in name:
                return frame
        return self.object_frame


class GraspCoMotionVerifier:
    """
    Confirma um grasp checando se o marcador do objeto se moveu de forma
    rígida junto com o marcador do gripper durante um lift.

    Não possui um nó ROS2 próprio — usa o tf2 Buffer já mantido pelo
    SpotService, que está inscrito na árvore /tf publicada pela ponte do
    OptiTrack.
    """

    def __init__(self, tf_buffer: object, config: OptiTrackConfig) -> None:
        self._tf = tf_buffer
        self._cfg = config

    def lookup_relative_translation(self, object_frame: str | None = None) -> Vector3 | None:
        """Translação do object_frame (ou do frame dado) no referencial do gripper_frame.

        Retorna None se o transform não estiver disponível (marcador
        ocluso, ponte do OptiTrack fora do ar, etc.) — não é uma exceção,
        é um estado esperado que o chamador decide como tratar.
        """
        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import ConnectivityException, ExtrapolationException, LookupException

        try:
            transform = self._tf.lookup_transform(
                self._cfg.gripper_frame, object_frame or self._cfg.object_frame, Time(),
                timeout=Duration(seconds=self._cfg.lookup_timeout_s),
            )
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None

        t = transform.transform.translation
        return (t.x, t.y, t.z)

    def check(self, before: Vector3, after: Vector3) -> tuple[bool, float]:
        """Compara duas translações relativas e retorna (co_motion, drift_m)."""
        drift = math.dist(before, after)
        return drift <= self._cfg.position_tolerance_m, round(drift, 4)
