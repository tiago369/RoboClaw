"""
pick_place.py
=============
PickAndPlacePipeline — ação spot_arm(pick_and_place): pega `object_name` e
o solta em cima de `target_name` (empilhar / colocar sobre).

Percepção dos dois objetos ANTES do pick, da pose em que o braço já está
(a câmera é a da mão — depois do pick o alvo sai de vista); a pose de place é calculada
por PlacePlanner (place_planner.py) a partir dos candidatos GraspGen do alvo
e da altura dos dois objetos. Sequência:

  open_gripper → move_to_home
       → segment/GraspGen(alvo) → capture_place_target
       → segment/GraspGen/cuRobo(objeto) → capture_held_object
       → execute_grasp(close) → checagem do gripper (arm_f1x)
       → lift → plan_place → execute_grasp(open) → recuo para cima
       → move_to_home → segment(objeto) → check_stack (o objeto ficou em cima?)

Se o place falha depois do pick, o objeto é devolvido à mesa (desce o lift e
abre) em vez de ficar no ar até a próxima chamada abrir o gripper.

Uma tentativa só: sem retry automático (cada grasp físico repetido custa
tempo e chamadas ao Gemini; o agente decide se tenta de novo).
"""
from __future__ import annotations

import json
from typing import Any

# Sobe o objeto antes de ir até o alvo: o braço vai em linha até a pose de
# place, e partindo de cima a base do objeto nunca desce abaixo da altura
# final (topo do alvo + clearance) no caminho.
_LIFT_M = 0.15
# Recuo do hand depois de soltar, para não arrastar a pilha ao sair.
_RETREAT_M = 0.10
# Chamadas de generate_grasps no alvo antes de desistir: o place usa os
# candidatos do alvo, e da pose de observação um cubo chegou a receber só
# grasps laterais (nenhum dentro do limite de inclinação) em várias chamadas
# seguidas. GraspGen é estocástico, então cada chamada sobre a mesma nuvem
# segmentada é uma nova amostra.
_TARGET_GRASPGEN_ATTEMPTS = 3


def _parse(result_json: str) -> dict:
    return json.loads(result_json)


class PickAndPlacePipeline:
    def __init__(self, tool: Any) -> None:
        self._tool = tool
        self._svc = tool._svc

    def _step(self, action: str, result: str) -> dict:
        self._tool._store(action, result)
        return _parse(result)

    async def run(self, object_name: str, target_name: str, clearance_m: float) -> str:
        svc = self._svc
        steps: list[str] = []

        def failed(phase: str, data: dict) -> str:
            done = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps))
            return f"pick_and_place falhou em {phase}: {data.get('error')}" + (f"\nConcluído antes:\n{done}" if done else "")

        # Abre e vai para a home antes de perceber os dois objetos. Tirado em
        # 2026-10-01 (a home de então, z=0.199, cortava os objetos da imagem)
        # e de volta em 2026-10-02: a home agora é a pose de observação da
        # mesa (z=0.497), e sem ela a percepção usava a pose em que o braço
        # estivesse -- no S3 trial 102, baixo na mesa depois de um
        # full_grasp_pipeline, de onde o alvo não aparecia (30 chamadas ao
        # Gemini sem achar o 'yellow block').
        await svc.open_gripper()
        await svc.move_to_home()

        # 1. Alvo — percebido primeiro, fixado em body
        d = self._step("segment_object", await svc.segment_object(target_name))
        self._tool._note_segmentation(target_name, d)
        if d.get("status") != "ok":
            return failed(f"segmentação do alvo '{target_name}'", d)
        for _ in range(_TARGET_GRASPGEN_ATTEMPTS):
            d = self._step("generate_grasps", await svc.generate_grasps())
            if d.get("status") == "ok":
                break
        else:
            return failed(
                f"GraspGen do alvo '{target_name}' ({_TARGET_GRASPGEN_ATTEMPTS} tentativas)", d)
        d = self._step("capture_place_target", svc.capture_place_target(target_name))
        if d.get("status") != "ok":
            return failed("captura do alvo", d)
        steps.append(f"Alvo '{target_name}': topo em z={d['target_top_z']} (body), {d['n_candidates']} candidatos de place")

        # 2. Objeto — percebido e planejado
        d = self._step("segment_object", await svc.segment_object(object_name))
        self._tool._note_segmentation(object_name, d)
        if d.get("status") != "ok":
            return failed(f"segmentação de '{object_name}'", d)
        d = self._step("generate_grasps", await svc.generate_grasps())
        if d.get("status") != "ok":
            return failed(f"GraspGen de '{object_name}'", d)
        d = self._step("plan_trajectory", await svc.plan_trajectory())
        if d.get("status") != "ok":
            return failed(f"planejamento do grasp de '{object_name}'", d)
        d = self._step("capture_held_object", svc.capture_held_object())
        if d.get("status") != "ok":
            return failed("captura do objeto", d)

        # 3. Pick
        d = self._step("execute_grasp", await svc.execute_grasp(close_gripper=True))
        self._tool._note_grasp(object_name, d)
        if d.get("status") != "ok":
            return failed(f"execução do grasp de '{object_name}'", d)
        if d.get("holding_object") is False:
            return failed("checagem do gripper", {"error": (
                f"gripper não segurou o objeto (arm_f1x={d.get('gripper_position_rad')} rad, "
                f"{d.get('gripper_state') or 'sem estado'}) — "
                f"'{object_name}' não foi pego")})
        steps.append(f"Pegou '{object_name}' (arm_f1x={d.get('gripper_position_rad')} rad)")

        d = self._step("move_arm_up", await svc.arm_move_cartesian(dz=_LIFT_M))
        if d.get("status") != "ok":
            await svc.open_gripper()
            return failed("lift", d) + f"\n'{object_name}' solto onde foi pego."

        # 4. Place
        d = self._step("plan_place", await svc.plan_place(clearance_m=clearance_m))
        if d.get("status") != "ok":
            # S3 trial 114: cuRobo sem pose para o place deixou o cubo no ar;
            # a chamada seguinte abriu o gripper e o derrubou.
            await self._put_back()
            return failed(f"planejamento do place sobre '{target_name}'", d) + (
                f"\n'{object_name}' devolvido à mesa onde foi pego.")
        tp = d["target_pose"]["position"]
        steps.append(f"Place planejado em ({tp['x']:.3f}, {tp['y']:.3f}, {tp['z']:.3f}) body")

        d = self._step("execute_grasp", await svc.execute_grasp(close_gripper=False))
        if d.get("status") != "ok":
            return failed(f"execução do place sobre '{target_name}'", d)
        steps.append(f"Soltou '{object_name}' sobre '{target_name}'")

        self._step("move_arm_up", await svc.arm_move_cartesian(dz=_RETREAT_M))

        # 5. Soltar com sucesso no hardware não prova que a pilha ficou de pé:
        # da home, segmenta o objeto de novo e compara o topo dele com o do alvo.
        stack = f"{object_name} sobre {target_name}"
        await svc.move_to_home()
        d = self._step("segment_object", await svc.segment_object(object_name))
        if d.get("status") != "ok":
            # Sem nuvem não há medida: fica a verificação visual.
            svc.pending_grasp_verification = stack
            steps.append(f"Pilha não medida ('{object_name}' não segmentado depois do place)")
        else:
            d = self._step("check_stack", svc.check_stack(object_name))
            if d.get("status") != "ok":
                svc.failed_grasp = stack
                return failed("checagem da pilha", d)
            steps.append(
                f"Pilha confirmada pela altura: topo de '{object_name}' "
                f"{d['rise_m'] * 100:.1f} cm acima do topo de '{target_name}'")
        return f"pick_and_place de '{object_name}' sobre '{target_name}':\n" + "\n".join(
            f"  {i+1}. {s}" for i, s in enumerate(steps))

    async def _put_back(self) -> None:
        """Desce o lift e abre: devolve o objeto segurado à mesa, onde foi pego."""
        self._step("move_arm_down", await self._svc.arm_move_cartesian(dz=-_LIFT_M))
        await self._svc.open_gripper()
