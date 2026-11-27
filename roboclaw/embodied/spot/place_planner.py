"""
place_planner.py
================
PlacePlanner — calcula a pose de place (soltar o objeto segurado em cima de
um objeto-alvo) a partir da percepção dos DOIS objetos, feita antes do pick.

Por que antes do pick: a câmera é a da mão — depois de pegar o objeto, o
braço sai da home e o alvo sai do campo de visão (ou fica encoberto pelo
próprio objeto segurado). Como a base não se move durante o pick-and-place,
tudo o que for fixado no frame body continua válido até o place.

Fluxo (orquestrado por pick_place.PickAndPlacePipeline):
  1. segment_object(alvo) + generate_grasps()  → capture_target()
     guarda os candidatos GraspGen do alvo (corrigidos para o Spot, em body)
     e o topo/base do alvo (nuvem segmentada, em body).
  2. segment_object(objeto) + generate_grasps() + plan_trajectory()
     → capture_held() guarda a base do objeto a ser pego (em body).
  3. execute_grasp(close) → lift → plan_place(clearance_m)
  4. execute_grasp(close_gripper=False) solta na pose planejada.

Altura do place (a "offset"): a mão desce reto (aproximação vertical fixa,
ver GraspTrajectoryPlanner._fused_orientation), então o objeto pendurado
mantém a mesma distância vertical mão→base que tinha no grasp:
    z_mão_place = z_mão_grasp + (topo_alvo − base_objeto) + clearance
xy e orientação vêm dos candidatos GraspGen do alvo (cuRobo escolhe o
primeiro alcançável).

Premissa: a base de cada objeto é o z mínimo da sua nuvem segmentada. Se a
câmera só viu o topo de um objeto, a base estimada fica alta demais; por isso
usa-se a MENOR base entre objeto e alvo como estimativa da superfície comum
(os dois apoiados na mesma mesa). Objetos em superfícies diferentes quebram
essa premissa.
"""
from __future__ import annotations

import json
from typing import Any

from roboclaw.embodied.spot.failures import FailureCategory

# check_stack: o objeto solto conta como empilhado se o topo da sua nuvem
# ficar pelo menos isto acima do topo do alvo. Empilhado, a diferença é a
# altura medida do objeto (3.5-6 cm para cubos de 6.5 cm em 2026-10-01); caído
# ao lado de um alvo do mesmo tamanho, ~0 (S3 trial 114: torre caída relatada
# como sucesso).
_STACK_MIN_RISE_M = 0.025

# cu_robo_node lowers every goal it receives by this much (Spot's gripper
# depth minus GraspGen's, _GRIPPER_DEPTH_OFFSET_M there). place_hand_z is
# already the final hand height (it comes from the grasp's achieved TF), so
# it's sent this much higher to land where it was planned.
_CU_ROBO_DEPTH_OFFSET_M = 0.28 - 0.1034


class PlacePlanner:
    """Colabora com SpotService (`service`) e seu GraspTrajectoryPlanner."""

    def __init__(self, service: Any) -> None:
        self._svc = service
        self._target_name: str | None = None
        self._target_candidates: list | None = None
        self._target_extent: tuple[float, float] | None = None
        self._held_bottom_z: float | None = None

    def capture_target(self, target_name: str) -> str:
        built = self._svc._grasp_trajectory.body_candidates()
        if isinstance(built, str):
            return built
        transform, poses = built
        extent = self._svc._grasp_trajectory.cloud_z_extent_body(transform)
        if extent is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.SEGMENTATION,
                "error": f"Nuvem segmentada de '{target_name}' vazia.",
            })
        self._target_name = target_name
        self._target_candidates = poses
        self._target_extent = extent
        self._held_bottom_z = None
        return json.dumps({
            "status": "ok", "action": "capture_place_target", "target_name": target_name,
            "n_candidates": len(poses),
            "target_bottom_z": round(extent[0], 4), "target_top_z": round(extent[1], 4),
        })

    def capture_held(self) -> str:
        built = self._svc._grasp_trajectory.body_candidates()
        if isinstance(built, str):
            return built
        extent = self._svc._grasp_trajectory.cloud_z_extent_body(built[0])
        if extent is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.SEGMENTATION,
                "error": "Nuvem segmentada do objeto a pegar vazia.",
            })
        self._held_bottom_z = extent[0]
        return json.dumps({
            "status": "ok", "action": "capture_held_object",
            "held_bottom_z": round(extent[0], 4), "held_top_z": round(extent[1], 4),
        })

    def check_stack(self, object_name: str) -> str:
        """Depois do place: compara o topo da última nuvem segmentada (o objeto
        solto, segmentado de novo da home) com o topo do alvo capturado antes
        do pick. status ok = empilhado; error = o objeto não ficou em cima."""
        if self._target_extent is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.PLACE,
                "error": "Alvo do place não capturado (capture_place_target).",
            })
        from rclpy.time import Time

        svc = self._svc
        frame = svc._last_segmented_points.header.frame_id
        transform = svc._tf_buffer.lookup_transform("body", frame, Time())
        extent = svc._grasp_trajectory.cloud_z_extent_body(transform)
        if extent is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.SEGMENTATION,
                "error": f"Nuvem segmentada de '{object_name}' vazia.",
            })
        target_top_z = self._target_extent[1]
        rise = extent[1] - target_top_z
        stacked = rise >= _STACK_MIN_RISE_M
        return json.dumps({
            "status": "ok" if stacked else "error", "action": "check_stack",
            "placed_top_z": round(extent[1], 4), "target_top_z": round(target_top_z, 4),
            "rise_m": round(rise, 4),
            **({} if stacked else {
                "failure_category": FailureCategory.PLACE,
                "error": (
                    f"'{object_name}' não ficou sobre '{self._target_name}': o topo dele está "
                    f"{rise * 100:.1f} cm acima do topo do alvo (empilhado seria >= "
                    f"{_STACK_MIN_RISE_M * 100:.1f} cm) — caiu ou foi solto fora do alvo."),
            }),
        })

    async def plan(self, grasp_hand_z: float, clearance_m: float, timeout_s: float) -> str:
        if self._target_candidates is None or self._held_bottom_z is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.PLANNING,
                "error": "Alvo/objeto do place não capturados (capture_place_target/capture_held_object).",
            })
        from geometry_msgs.msg import Pose

        target_bottom_z, target_top_z = self._target_extent
        held_bottom_z = min(self._held_bottom_z, target_bottom_z)
        place_hand_z = grasp_hand_z + (target_top_z - held_bottom_z) + clearance_m

        poses = []
        for c in self._target_candidates:
            p = Pose()
            p.position.x, p.position.y = c.position.x, c.position.y
            p.position.z = place_hand_z + _CU_ROBO_DEPTH_OFFSET_M
            p.orientation = c.orientation
            poses.append(p)

        result = json.loads(await self._svc._grasp_trajectory.request_plan(poses, timeout_s))
        if result.get("status") == "ok":
            result.update({
                "action": "plan_place", "target_name": self._target_name,
                "grasp_hand_z": round(grasp_hand_z, 4), "held_bottom_z": round(held_bottom_z, 4),
                "target_top_z": round(target_top_z, 4), "clearance_m": clearance_m,
            })
            result.pop("note", None)
        return json.dumps(result)
