"""
grasp_trajectory.py
====================
GraspTrajectoryPlanner — Fase 3 do pipeline de grasp (plan_trajectory).

Extraído de SpotService (service.py) para manter o arquivo abaixo do limite
de 1000 linhas do projeto, e porque esta é uma responsabilidade coesa própria
(escolher/validar a pose alvo entre os candidatos de generate_grasps) —
mesmo padrão de colaboração já usado por arm_pose_control.ArmPoseController:
SpotService continua dona dos recursos ROS2 compartilhados (nó, tf_buffer,
curobo_client) e só delega para uma instância deste planner.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from roboclaw.embodied.spot.failures import FailureCategory


class GraspTrajectoryPlanner:
    """Fase 3 (plan_trajectory) — valida os candidatos de generate_grasps()
    via cuRobo (cu_robo_service) e aplica a correção de profundidade do
    gripper Panda->Spot.

    Colabora com uma instância de SpotService (`service`) para os recursos
    ROS2 compartilhados (_ensure_ready, _ensure_grasp_clients, _curobo_client,
    _tf_buffer, _node, _await_future, _last_grasp_poses, _last_target_pose).
    """

    def __init__(self, service: Any) -> None:
        self._svc = service

    def _object_average_z(self) -> float | None:
        """Z médio, na PRÓPRIA convenção de frame da câmera/nuvem
        segmentada (NÃO transformado para body) — mesmo frame nativo em
        que `_last_grasp_poses` chega de generate_grasps(), antes de
        qualquer `do_transform_pose`.

        Deliberadamente mantido no frame nativo da câmera, não em body:
        "ultrapassar o objeto" só tem um significado direto e sem ambiguidade
        de sinal no eixo de profundidade da própria câmera (Z crescente =
        mais longe da câmera = mais além do objeto) — foi assim que o
        usuário identificou o problema, olhando a janela de visualização
        (que mostra a nuvem no frame da câmera, não em body). Tentar
        traduzir essa regra para o frame body (onde o eixo Z tem um
        significado geométrico diferente, e a relação de sinal entre os
        dois depende da orientação da câmera) foi tentado antes e gerou a
        direção errada do clamp. Retornar no frame nativo evita esse
        problema por construção — o clamp é aplicado em _corrected_candidates
        ANTES de transformar o candidato para body, no mesmo frame em que
        esta média foi calculada.
        """
        if not hasattr(self._svc, "_last_segmented_points") or self._svc._last_segmented_points is None:
            return None

        from sensor_msgs_py import point_cloud2
        import numpy as np

        pc_data = point_cloud2.read_points(
            self._svc._last_segmented_points, field_names=("x", "y", "z"), skip_nans=True
        )
        if pc_data.size == 0:
            return None

        return float(np.mean(pc_data["z"]))

    def _corrected_candidates(self, transform, object_avg_z: float | None):
        """Aplica a correção de profundidade do gripper Panda->Spot + o
        pull-back horizontal da garra estática aos top-5 candidatos de
        generate_grasps() — fundindo a orientação de CADA candidato (de
        GraspNet) com uma aproximação vertical fixa (ver _fused_orientation).
        Não deixa o candidato BRUTO (antes do transform pra body) ir mais
        além de `object_avg_z` (ver _object_average_z), no frame nativo da
        câmera — teto de segurança derivado do próprio objeto sensoriado,
        não de uma altura de mesa/piso assumida.

        Sem clamp de altura assumida (removido 2026-08-04, a pedido do
        usuário): a posição de GraspNet já vem do depth real da câmera —
        segunda-adivinhar isso com uma altura de mesa/piso hardcoded
        (`_TABLE_HEIGHT_ABOVE_FLOOR_M`, removido) tornava o grasp dependente
        de um pressuposto sobre o ambiente, não sobre o objeto. Esse
        pressuposto quebrou silenciosamente após um reboot do robô: Boston
        Dynamics referencia o Z do frame odom/vision ao plano do chão NO
        BOOT, então a mesma altura assumida de mesa, combinada com uma nova
        leitura de /odometry pós-reboot, produzia um clamp ~20cm mais alto
        que a superfície real — a mesa não tinha mudado, a referência de
        odometria sim. Confiar na profundidade sensoriada de GraspNet (mais
        as correções de geometria do gripper abaixo, que são sobre o
        gripper, não sobre o ambiente) é agnóstico a mesa/piso/reboot por
        construção.

        Histórico da decisão (2026-08-04): a orientação fixa original
        (euler 117.4/88.8/117.4 + roll de 90°) foi adotada porque a
        orientação por-candidato do GraspNet tinha causado dois table
        strikes reais numa sessão anterior (quando cuRobo estava
        quebrado/bypassado, sem nenhuma verificação de alcançabilidade).
        Mas a fixa não se adapta à orientação real do objeto — no robô
        real, um grasp bem-sucedido parou de funcionar depois que a caixa
        girou levemente entre tentativas. Trocar para a orientação bruta de
        GraspNet resolveu a adaptação, mas criou um problema novo e mais
        grave: um candidato aproximando quase na horizontal (~90° do eixo
        da caixa) cravou o gripper direto na caixa em vez de descer sobre
        ela. A fusão abaixo é o meio-termo: usa o eixo de abertura das
        garras de GraspNet (o que importava para acompanhar a forma real do
        objeto) mas força a direção de aproximação a ser vertical (para
        baixo) sempre — elimina o modo de falha "atravessar o objeto" sem
        perder a adaptação à orientação real dele.
        """
        from geometry_msgs.msg import Pose
        from tf2_geometry_msgs import do_transform_pose
        from scipy.spatial.transform import Rotation as ScipyRotation
        import numpy as np

        # generate_grasps() is served by graspgen_node.py (GraspGen,
        # Robotiq 2F-140 checkpoint) as of the current grasp_pipeline.launch.py
        # -- NOT contact_graspnet_node.py's Franka Panda/Contact-GraspNet
        # checkpoint, even though both share the contact_graspnet_service
        # name (see graspgen_node.py's module docstring). GraspGen's own
        # on-object check (compute_on_object_mask in graspgen_node.py) uses
        # gripper_depth_m=0.1034 as the distance from its returned pose's
        # translation to the actual contact point along the approach axis --
        # that's the standoff baked into candidates arriving here, NOT
        # Panda's 0.0584m (gripper_control_points/panda.npy in the vendored
        # Contact-GraspNet library). Using the wrong (smaller) standoff here
        # was pulling the wrist back ~4.5cm too far, on top of a since-fixed
        # depth-registration bug in the perception stage (see
        # gemini_segmentation.py history) -- both were pushing the commanded
        # pose in the same "away from the object" direction, compounding
        # into the larger real-robot offset reported 2026-08-12. Spot's
        # actual fingertip reaches further past arm_link_wr1 (arm_f1x's
        # joint origin alone is 0.11745m out, plus the finger link's own
        # length beyond that joint) — feeding the raw candidate position
        # straight to Spot means the real, longer fingers overshoot past the
        # intended contact point. Corrected here along the fused
        # (now-fixed-vertical) approach direction, same for every candidate.
        _INCOMING_GRIPPER_DEPTH_M = 0.1034  # GraspGen/Robotiq 2F-140, NOT Panda
        _SPOT_GRIPPER_DEPTH_M = 0.28
        _GRIPPER_DEPTH_OFFSET_M = _SPOT_GRIPPER_DEPTH_M - _INCOMING_GRIPPER_DEPTH_M
        # Same XY fix as grasp_pipeline's cu_robo_node.py (2026-10-01, which
        # takes priority -- keep the two in sync): the goal's XY comes from
        # the candidate's grasp center, 0.195m along its own (up to 15deg
        # tilted) approach axis from the wrist (`depth` of GraspGen's
        # config/grippers/robotiq_2f_140.yaml), not from the wrist itself.
        # Keeping the wrist's XY while forcing the approach vertical put the
        # hand ~6.8cm off a 6.5cm cube on the real robot. The 5cm horizontal
        # pull-back that used to follow is gone too: it moved the hand toward
        # the body origin, off the object, and cu_robo_node dropped its own
        # version of it at the same time.
        #
        # Z is left at the raw candidate's: cu_robo_node now applies the
        # Spot depth correction itself (-_GRIPPER_DEPTH_OFFSET_M in z, since
        # 2026-08-26), so the old +offset here cancelled it and left the hand
        # at the raw wrist height, ~17cm above where the direct pipeline
        # (which grasped correctly on 2026-10-01) puts it. PlacePlanner adds
        # the offset back to its place poses for the same reason.
        _GRASP_CENTER_DEPTH_M = 0.195
        # Grasp goal raised 1 cm (2026-10-02, user request): the fingers hit the table before
        # reaching the goal (S3 hands stalled 1-3 cm above it). Place poses replace z with their
        # own height (PlacePlanner.plan), so this only moves grasps.
        # 1 -> 2 cm (2026-10-07, user request): the gripper still went into the table.
        # 2 -> 5 cm (2026-10-07, user request, after trial 130): still hitting the table.
        # 5 -> 4 cm (2026-10-07, user request, after S3 trial 146): 5 cm grasped too high.
        _GRASP_LIFT_M = 0.04
        approach_dir = np.array([0.0, 0.0, -1.0])  # fixed straight-down, in body frame
        # The goal's height above is still GraspGen's wrist height, which varies with the candidate
        # (contact point anywhere along the faces, approach tilted up to ~15 deg) -- once the approach
        # is forced vertical that spread lands as the hand's height: 56 mm on the same red cube in
        # the same scene (2026-10-13), and the high ones grasp only the top edge, closing empty or
        # slipping on the lift (Scenario 5a: 26% empty closes that day vs 4-6% on 10-02..10-09;
        # cube misses at 72-83 mm above the table). So the height is bounded by the segmented
        # object itself: hand at most _MAX_ABOVE_TOP_M above its top, and at least
        # _MIN_ABOVE_TABLE_M above its bottom (the table, which the fingers hit before the 4 cm lift
        # above). cu_robo_node then lowers the goal by _GRIPPER_DEPTH_OFFSET_M, so the bounds are
        # set on the goal it will send.
        # 15 -> 5 mm (2026-10-13, 6 test grasps): 0/6 empty closes, but the 2 grasps at +15..+17 mm
        # slipped on the lift (shallow, edge grasps); the deeper ones (+2, -16 mm) held.
        _MAX_ABOVE_TOP_M = 0.010
        _MIN_ABOVE_TABLE_M = 0.055
        extent = self.cloud_z_extent_body(transform)

        corrected_poses = []
        for candidate in self._svc._last_grasp_poses.poses[:5]:
            # Keep GraspNet's raw candidate at or in front of the object's
            # own average sensed depth, in the point cloud's own NATIVE
            # frame (camera), before any transform to body — confirmed on
            # the real robot (via the debug visualization, which shows the
            # cloud in this same native frame) that GraspNet's predicted
            # contact point can land past the segmented surface. Deeper
            # (past the object, "through" it) means larger Z in this native
            # depth-camera convention, so clamp down when the candidate
            # exceeds the object's own average Z here — not in body frame,
            # where the same rule would need a sign flip that depends on
            # the camera's mounted orientation and is easy to get backwards
            # (this was tried and got the direction wrong once already).
            candidate_z = candidate.position.z
            if object_avg_z is not None and candidate_z > object_avg_z:
                candidate_z = object_avg_z

            clamped_candidate = Pose()
            clamped_candidate.position.x = candidate.position.x
            clamped_candidate.position.y = candidate.position.y
            clamped_candidate.position.z = candidate_z
            clamped_candidate.orientation = candidate.orientation

            pose_in_body = do_transform_pose(clamped_candidate, transform)
            send_qx, send_qy, send_qz, send_qw = self._fused_orientation(pose_in_body.orientation)

            # GraspGen's position is its own wrist-like reference, and its
            # own fingertip contact point sits 0.1034m further along
            # approach_dir from that reference (gripper_depth_m in
            # graspgen_node.py). Spot's fingertip reaches 0.17m along the
            # same axis, i.e. further than GraspGen's assumed gripper — so
            # to land Spot's fingertip at that SAME contact point, the Spot
            # wrist must be pulled BACK (opposite approach_dir) by the depth
            # difference, not pushed further forward. Adding along
            # approach_dir here (as before) pushed the wrist past the
            # contact point instead of holding it back from it — confirmed
            # on the real robot as the ~0.36m overshoot that made
            # plan_trajectory reject every candidate as unreachable.
            position = np.array([pose_in_body.position.x, pose_in_body.position.y, pose_in_body.position.z])
            pulled_back = position.copy()
            o = pose_in_body.orientation
            raw_approach = ScipyRotation.from_quat([o.x, o.y, o.z, o.w]).apply([0.0, 0.0, 1.0])
            pulled_back[:2] = (position + _GRASP_CENTER_DEPTH_M * raw_approach)[:2]

            goal_z = pulled_back[2] + _GRASP_LIFT_M
            if extent is not None:
                bottom, top = extent
                goal_z = min(goal_z, top + _MAX_ABOVE_TOP_M + _GRIPPER_DEPTH_OFFSET_M)
                goal_z = max(goal_z, bottom + _MIN_ABOVE_TABLE_M + _GRIPPER_DEPTH_OFFSET_M)

            corrected = Pose()
            corrected.position.x, corrected.position.y, corrected.position.z = (
                float(pulled_back[0]), float(pulled_back[1]), float(goal_z)
            )
            corrected.orientation.x, corrected.orientation.y = float(send_qx), float(send_qy)
            corrected.orientation.z, corrected.orientation.w = float(send_qz), float(send_qw)
            corrected_poses.append(corrected)

        return corrected_poses

    def _write_debug_visualization(self, transform, corrected_poses) -> None:
        """Escreve a nuvem segmentada + candidatos brutos (GraspNet) +
        candidatos corrigidos, todos transformados para body, num arquivo
        compartilhado (~/.roboclaw/debug/last_grasp_debug.npz) para
        inspeção via Open3D FORA de qualquer container.

        roboclaw-ros-bridge não tem X11/open3d (deliberadamente mínimo —
        ver Dockerfile.ros_bridge) e curobo_container, que tem os dois, já
        terminou sua própria chamada de serviço antes de RoboClaw calcular
        as correções — não há como abrir a janela combinada em nenhum dos
        dois containers no momento certo. ~/.roboclaw já é montado em
        roboclaw-ros-bridge (/root/.roboclaw) E existe direto no host, que
        por sua vez já tem open3d + DISPLAY — então esta função só escreve
        o arquivo; um script separado no host (fora de qualquer container)
        é quem efetivamente abre a janela.

        Best-effort, nunca deve derrubar o pipeline real: qualquer falha
        aqui é silenciosamente ignorada.
        """
        try:
            import os
            import numpy as np
            from sensor_msgs_py import point_cloud2
            from scipy.spatial.transform import Rotation as ScipyRotation

            if not hasattr(self._svc, "_last_segmented_points") or self._svc._last_segmented_points is None:
                return

            pc_data = point_cloud2.read_points(
                self._svc._last_segmented_points, field_names=("x", "y", "z"), skip_nans=True
            )
            if pc_data.size == 0:
                return
            points_native = np.column_stack([pc_data["x"], pc_data["y"], pc_data["z"]]).astype(np.float64)

            t = transform.transform.translation
            q = transform.transform.rotation
            rot = ScipyRotation.from_quat([q.x, q.y, q.z, q.w])
            translation = np.array([t.x, t.y, t.z])

            points_body = rot.apply(points_native) + translation

            raw_rows = []
            for candidate in self._svc._last_grasp_poses.poses[:5]:
                pos_body = rot.apply([candidate.position.x, candidate.position.y, candidate.position.z]) + translation
                cand_rot = ScipyRotation.from_quat(
                    [candidate.orientation.x, candidate.orientation.y, candidate.orientation.z, candidate.orientation.w]
                )
                rqx, rqy, rqz, rqw = (rot * cand_rot).as_quat()
                raw_rows.append([pos_body[0], pos_body[1], pos_body[2], rqx, rqy, rqz, rqw])

            corrected_rows = [
                [p.position.x, p.position.y, p.position.z,
                 p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                for p in corrected_poses
            ]

            debug_dir = os.path.expanduser("~/.roboclaw/debug")
            os.makedirs(debug_dir, exist_ok=True)
            np.savez(
                os.path.join(debug_dir, "last_grasp_debug.npz"),
                points_body=points_body,
                raw_poses_body=np.array(raw_rows),
                corrected_poses_body=np.array(corrected_rows),
                # camera(source_frame) -> body TF used this run, saved so
                # replay_grasp_pipeline.py can reapply the same real
                # hand->body geometry to a saved/replayed point cloud
                # without needing the robot connected for a fresh TF lookup.
                transform_translation=np.array([t.x, t.y, t.z]),
                transform_quat_xyzw=np.array([q.x, q.y, q.z, q.w]),
                transform_source_frame=self._svc._last_grasp_poses.header.frame_id,
            )
        except Exception:
            pass

    @staticmethod
    def _fused_orientation(o) -> tuple[float, float, float, float]:
        """Funde a orientação de um candidato de GraspNet com uma
        aproximação vertical fixa: mantém o eixo de abertura das garras do
        candidato (projetado no plano horizontal), mas substitui a direção
        de aproximação dele por reto-para-baixo.

        Contact-GraspNet usa a convenção da Franka Panda: aproximação no
        eixo LOCAL +Z (não +X — esse é só depois do remap de
        cu_robo_node.cu_robo_processing para a convenção arm_link_wr1 do
        Spot). O eixo de abertura das garras (local Y) é o único que NÃO
        muda nesse remap (verificado numericamente: a rotação -90° em Y do
        remap deixa o eixo Y intocado, só troca X e Z) — por isso dá pra
        pegá-lo direto da orientação bruta de GraspNet sem se preocupar com
        a convenção.

        Constrói a nova orientação já na convenção do Spot (X=aproximação,
        Y=garras) e pré-compensa com o inverso do remap de cu_robo_node —
        mesma técnica usada para o bug de double-remap encontrado antes
        hoje — para que a multiplicação dele cancele e o braço termine
        exatamente na orientação fundida pretendida.
        """
        from scipy.spatial.transform import Rotation as ScipyRotation
        import numpy as np

        candidate_rot = ScipyRotation.from_quat([o.x, o.y, o.z, o.w])
        jaw_raw = candidate_rot.apply([0.0, 1.0, 0.0])  # GraspNet local Y == Spot local Y

        jaw_horizontal = np.array([jaw_raw[0], jaw_raw[1], 0.0])
        jaw_norm = np.linalg.norm(jaw_horizontal)
        if jaw_norm < 1e-3:
            # Degenerate: candidate's own jaw axis is nearly vertical, so
            # its horizontal projection is unstable. Fall back to a fixed
            # horizontal direction rather than dividing by ~0 — safe
            # (still a valid, if arbitrary, horizontal jaw alignment) and
            # shouldn't come up for a normal top-down grasp candidate.
            jaw_horizontal = np.array([1.0, 0.0, 0.0])
        else:
            jaw_horizontal = jaw_horizontal / jaw_norm

        approach_new = np.array([0.0, 0.0, -1.0])  # Spot local X, fixed straight-down
        third_axis = np.cross(approach_new, jaw_horizontal)  # Spot local Z, right-handed

        fused_rot = ScipyRotation.from_matrix(
            np.column_stack([approach_new, jaw_horizontal, third_axis])
        )

        _GRIPPER_FRAME_FIX = ScipyRotation.from_euler("y", -90, degrees=True)
        sendable_rot = fused_rot * _GRIPPER_FRAME_FIX.inv()
        return tuple(sendable_rot.as_quat())

    async def plan(self, timeout_s: float = 90.0) -> str:
        """
        Fase 3 — Planejamento: cuRobo (cu_robo_service) valida alcançabilidade
        cinemática e self-collision entre os top-5 candidatos de
        generate_grasps() (na ordem de score), e retorna o primeiro que
        conseguir planejar. Restaurado em 2026-08-04 depois de 4 bugs
        corrigidos e verificados em cu_robo_node.py — antes disso, cuRobo
        rejeitava 100% das goals e este método bypassava tudo.

        IMPORTANTE — o que isto NÃO cobre: cu_robo_node roda com
        world_model=None (sem colisão contra mesa/piso) e
        self_collision_check=False (esferas de colisão aproximadas demais —
        ver comentário em cu_robo_node.py). cuRobo aqui só garante
        alcançabilidade cinemática, não que o caminho evita a mesa. Não há
        mais nenhum clamp de altura assumida compensando isso (removido
        2026-08-04, ver _corrected_candidates) — a proteção agora é confiar
        na profundidade real sensoriada por GraspNet em vez de uma altura de
        mesa/piso hardcoded, que quebrava silenciosamente após qualquer
        reboot do robô (a referência de /odometry muda, a mesa não). Ainda
        assim, o candidato bruto de cada GraspNet não ultrapassa o Z médio
        da própria nuvem de pontos segmentada, NO FRAME NATIVO da câmera,
        antes do transform pra body (`_object_average_z`/
        `_corrected_candidates`) — confirmado no robô real (pela janela de
        visualização) que a pose calculada por GraspNet pode ficar mais
        além do que o objeto sensoriado; esse teto vem do objeto, não do
        ambiente, então continua agnóstico a mesa/piso.

        Orientação: cada candidato FUNDE o eixo de abertura das garras de
        GraspNet (acompanha a forma real do objeto) com uma direção de
        aproximação vertical fixa (reto para baixo) — ver
        _fused_orientation e o histórico da decisão em
        _corrected_candidates. Nem a orientação fixa original (não se
        adapta ao objeto) nem a orientação bruta de GraspNet (aproximação
        por-candidato pode ser quase horizontal e cravar o gripper no
        objeto em vez de descer sobre ele — confirmado no robô real) eram
        suficientes isoladas; a fusão fica com a parte útil de cada uma.
        Profundidade do gripper Panda->Spot corrigida ao longo da direção
        de aproximação fundida (agora sempre vertical, igual para todos os
        candidatos).

        Returns:
            JSON com a target_pose escolhida por cuRobo, ou error se nenhum
            dos top-5 candidatos foi alcançável.
        """
        svc = self._svc
        svc._ensure_ready()
        svc._ensure_grasp_clients()

        built = self.body_candidates()
        if isinstance(built, str):
            return built
        transform, poses = built
        self._write_debug_visualization(transform, poses)
        return await self.request_plan(poses, timeout_s)

    def body_candidates(self):
        """Top-5 candidatos de generate_grasps() já corrigidos para o Spot e
        no frame body, mais o TF câmera->body usado. Retorna (transform,
        poses) ou o JSON de erro. Também usado por PlacePlanner para fixar os
        candidatos do objeto-alvo do place antes do braço sair da home."""
        svc = self._svc
        if not hasattr(svc, "_last_grasp_poses") or svc._last_grasp_poses is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.PLANNING,
                "error": "Nenhuma PoseArray disponível. Execute generate_grasps() primeiro.",
            })

        from rclpy.time import Time

        source_frame = svc._last_grasp_poses.header.frame_id
        try:
            transform = svc._tf_buffer.lookup_transform("body", source_frame, Time())
        except Exception as e:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.PLANNING,
                "error": f"TF lookup falhou ({source_frame} -> body): {e}",
            })

        return transform, self._corrected_candidates(transform, self._object_average_z())

    def cloud_z_extent_body(self, transform) -> tuple[float, float] | None:
        """(z mínimo, z máximo) da última nuvem segmentada no frame body —
        base e topo do objeto como a câmera o viu."""
        from sensor_msgs_py import point_cloud2
        from scipy.spatial.transform import Rotation as ScipyRotation
        import numpy as np

        pc_data = point_cloud2.read_points(
            self._svc._last_segmented_points, field_names=("x", "y", "z"), skip_nans=True
        )
        if pc_data.size == 0:
            return None
        points = np.column_stack([pc_data["x"], pc_data["y"], pc_data["z"]]).astype(np.float64)
        t = transform.transform.translation
        q = transform.transform.rotation
        z_body = ScipyRotation.from_quat([q.x, q.y, q.z, q.w]).apply(points)[:, 2] + t.z
        return float(z_body.min()), float(z_body.max())

    async def request_plan(self, poses, timeout_s: float) -> str:
        """Pede ao cuRobo o primeiro candidato alcançável entre `poses`
        (frame body) e guarda-o em _last_target_pose para execute_grasp."""
        svc = self._svc
        # Top-5, mesma convenção usada no resumo de generate_grasps() — limita
        # o pior caso de latência (cu_robo_node tenta cada candidato em
        # ordem, e cada tentativa de trajopt pode levar ~10-20s).
        from geometry_msgs.msg import PoseArray

        candidate_poses = PoseArray()
        candidate_poses.header.frame_id = "body"
        candidate_poses.header.stamp = svc._node.get_clock().now().to_msg()
        candidate_poses.poses = poses

        if not svc._curobo_client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": f"cu_robo_service não respondeu em {timeout_s}s",
            })

        from grasp_pipeline_interfaces.srv import TargetPoses

        req = TargetPoses.Request()
        req.grasp_poses = candidate_poses

        try:
            future = svc._curobo_client.call_async(req)
            res = await svc._await_future(future, timeout_s)
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "plan_trajectory timed out",
            })

        if not res.success:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.PLANNING,
                "error": "cuRobo não encontrou nenhuma pose alcançável (kinemática/self-collision) entre os candidatos.",
            })

        svc._last_target_pose = res.target_pose
        p = res.target_pose.pose

        return json.dumps({
            "status": "ok",
            "action": "plan_trajectory",
            "note": (
                "cuRobo validou alcançabilidade/self-collision entre os candidatos "
                "(gripper/depth já corrigido para Spot). Sem world model da mesa -- "
                "posição confia na profundidade real sensoriada, com teto baseado no "
                "Z médio do próprio objeto segmentado (não numa altura de mesa/piso "
                "assumida)."
            ),
            "target_pose": {
                "frame_id": res.target_pose.header.frame_id,
                "position": {"x": round(p.position.x, 4), "y": round(p.position.y, 4), "z": round(p.position.z, 4)},
                "orientation": {"x": round(p.orientation.x, 4), "y": round(p.orientation.y, 4),
                                "z": round(p.orientation.z, 4), "w": round(p.orientation.w, 4)},
            },
        })
