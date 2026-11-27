"""
service.py
==========
SpotService — wrapper ROS2 para o Spot com braço, integrado ao grasp_pipeline.

Expõe os 4 serviços reais do grasp_pipeline_interfaces:
  tree_d_segment_service   → ThreeDSegmentator (Gemini + depth → PointCloud2)
  contact_graspnet_service → Graspnet (PointCloud2 → PoseArray de grasps)
  cu_robo_service          → TargetPoses (PoseArray → PoseStamped planejada)
  grasping_service         → Grasping (PoseStamped + GripperCommand → executa)

Também expõe controle direto de base e câmera para o AgentLoop.
"""
from __future__ import annotations

import asyncio
import time
import json
import threading
from typing import Any

from roboclaw.embodied.spot.arm_pose_control import ArmPoseController
from roboclaw.embodied.spot.grasp_trajectory import GraspTrajectoryPlanner
from roboclaw.embodied.spot.gripper_state import GripperStateMonitor
from roboclaw.embodied.spot.place_planner import PlacePlanner
from roboclaw.embodied.spot.surface_place import SurfacePlacer
from roboclaw.embodied.spot.failures import FailureCategory
from roboclaw.embodied.spot.image_encoding import encode_rgb_jpeg_b64
from roboclaw.embodied.spot.localization_monitor import ADHERENCE_OK, LocalizationMonitor
from roboclaw.embodied.spot.navigation import Navigator
from roboclaw.embodied.spot.grasp_offset_injection import GraspOffsetInjector
from roboclaw.embodied.spot.occlusion_injection import OcclusionInjector
from roboclaw.embodied.spot.optitrack import GraspCoMotionVerifier, OptiTrackConfig
from roboclaw.embodied.spot.relocalizer import Relocalizer
from roboclaw.embodied.spot.orientation import quat_to_euler_deg
from roboclaw.embodied.spot.safety_guard import SafetyBounds, project_local_displacement

# Frames de localização da base: o global_frame do Nav2 e o robot_base_frame
# (ver nav2_params.yaml do container navigation).
_MAP_FRAME = "map"
_BASE_FRAME = "body"
# segment_object: o Gemini é chamado de novo enquanto responder sem o objeto
# ([]), até este tempo total; só então conta como falha de segmentação (pedido
# do usuário, 2026-10-02 -- antes eram 3 chamadas). O limite existe porque um
# objeto que não está na mesa (trials incorrect_assumption) nunca é achado.
# 60 -> 90 s com 3 -> 5 chamadas (2026-10-13, Cenário 5a): 37% dos acertos do
# S3/S7 vieram numa repetição, e o 'red cube' esgotava as 3 em ~46% das buscas.
_SEGMENTATION_BUDGET_S = 90.0
# ... e no máximo este número de chamadas (2026-10-07, pedido do usuário a partir
# do S3 trial 133): um objeto ausente gastava ~29 chamadas por busca e esgotava
# a cota gratuita do Gemini (20/dia por projeto) em um único trial.
_SEGMENTATION_MAX_ATTEMPTS = 5
# Lift da verificação OptiTrack (verify_grasp_optitrack), igual ao de tools.py _POST_GRASP_LIFT_M.
_OPTITRACK_LIFT_M = 0.15
# Espera entre uma resposta sem o objeto e a próxima pergunta (2026-10-07, pedido
# do usuário depois do S3 trial 144): o Gemini errou o cubo vermelho visível nas 3
# perguntas seguidas dos trials 134/139/143/144; a nova pergunta usa um quadro
# novo da câmera.
_SEGMENTATION_RETRY_WAIT_S = 10.0
# Os [] do Gemini se repetem para o mesmo texto (erros correlacionados), então
# cada repetição pergunta de outro jeito: o nome, o nome visto de cima (a câmera
# da mão olha a mesa de cima: um cubo aparece como um quadrado) e o nome com a
# forma trocada por um sinônimo; depois o ciclo recomeça. O episódio grava qual
# texto achou o objeto (segmentation_query).
_SEGMENTATION_SHAPE_SYNONYMS = {"cube": "block", "block": "cube", "profile": "bar"}


def _segmentation_queries(object_name: str) -> list[str]:
    synonym = " ".join(_SEGMENTATION_SHAPE_SYNONYMS.get(w, w) for w in object_name.split())
    queries = [object_name, f"{object_name}, seen from directly above", synonym]
    return list(dict.fromkeys(queries))


# frame_id da nuvem vazia que gemini_segmentation.py devolve quando os retries
# de 503 (ou as chaves de quota) se esgotam -- falha de API, não do modelo.
_GEMINI_UNAVAILABLE_FRAME_ID = "gemini_unavailable"
# Idem quando todas as chaves deram 429 (quota diária esgotada): repetir só
# gasta tempo -- o loop abaixo fez 393 chamadas em 60 s em 2026-10-07.
_GEMINI_QUOTA_FRAME_ID = "gemini_quota_exhausted"


class SpotServiceError(Exception):
    pass


class SpotService:
    """
    Ponto único de controle para todas as operações ROS2 do Spot.

    Todos os métodos são async — compatíveis com o AgentLoop assíncrono.
    Inicialização ROS2 é lazy: o nó só é criado na primeira chamada.
    """

    def __init__(
        self,
        node_name: str = "roboclaw_spot_node",
        optitrack_config: OptiTrackConfig | None = None,
        safety_bounds: SafetyBounds | None = None,
        adherence_ok: float | None = None,
    ) -> None:
        self._node_name = node_name
        self._node: Any = None
        self._executor: Any = None
        self._ros_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._ready = False

        # Verificação de grasp via OptiTrack (opcional — ver optitrack.py)
        self._optitrack_cfg = optitrack_config or OptiTrackConfig()
        self._tf_buffer: Any = None
        self._tf_listener: Any = None
        self._optitrack_verifier: GraspCoMotionVerifier | None = None
        # Injeção de offset do Cenário 5a (ver grasp_offset_injection.py)
        self._grasp_offset_injector = GraspOffsetInjector()
        # Injeção de oclusão do Cenário 5a (ver occlusion_injection.py)
        self._occlusion_injector = OcclusionInjector()
        self._last_segmented_object: str | None = None

        # Geofence de navegação (opcional — ver safety_guard.py)
        self._safety_bounds = safety_bounds or SafetyBounds()

        # Camera cache (preenchido por subscribers)
        self._latest_rgb: Any = None
        self._latest_depth: Any = None
        self._latest_k_matrix: Any = None
        self._cam_lock = threading.Lock()

        # Publishers
        self._cmd_vel_pub: Any = None
        self._arm_pose_pub: Any = None

        # Service clients — grasp_pipeline_interfaces (lazy, see _ensure_grasp_clients)
        self._seg_client: Any = None       # ThreeDSegmentator
        self._grasp_client: Any = None     # Graspnet
        self._curobo_client: Any = None    # TargetPoses
        self._grasping_client: Any = None  # Grasping
        self._grasp_clients_ready = False

        # Gripper clients — std_srvs/Trigger
        self._open_gripper_client: Any = None
        self._close_gripper_client: Any = None
        # Posturas fixas de juntas do próprio driver (ver reset_arm_posture).
        self._arm_stow_client: Any = None
        self._arm_carry_client: Any = None

        # Último estado de gripper comandado (0.0 fechado .. 1.0 aberto).
        # Preservado nos deslocamentos/rotações relativas do braço (arm_move_cartesian,
        # arm_rotate_ee) para que um nudge de posição não mexa no gripper —
        # grasping_service exige um GripperCommand em toda chamada, então algo
        # precisa ser reenviado; reenviar o último valor é o equivalente a "não mexer".
        self._last_gripper_position: float = 1.0

        # Gates de verificação da tarefa em curso — mecânicos, não apenas
        # avisos em texto que o LLM pode escolher ignorar:
        #   pending_scene_verification: nome do lugar visitado que está stale
        #     e ainda não foi reconfirmado visualmente. Enquanto setado,
        #     SpotArmTool recusa segment_object/full_grasp_pipeline.
        #   pending_grasp_verification: nome do objeto de um grasp/place que
        #     teve sucesso no hardware mas nunca foi checado por
        #     spot_perception(verify_scene/describe_scene). Enquanto setado,
        #     o AgentLoop força uma verificação antes de aceitar a resposta
        #     final do turno como definitiva.
        # Ambos são limpos por spot_perception(verify_scene/describe_scene).
        self.pending_scene_verification: str | None = None
        self.pending_grasp_verification: str | None = None
        #   object_not_found: objeto cuja segmentação falhou neste turno —
        #     spot_base recusa movimentos (ver SpotTool._search_refusal).
        #   failed_grasp: objeto do último close que não segurou nada — o
        #     AgentLoop avisa se a resposta final não reportar a falha.
        # Estes dois o AgentLoop limpa a cada mensagem nova do usuário.
        self.object_not_found: str | None = None
        self.failed_grasp: str | None = None

        # Pose do braço — leitura via TF e comando via grasping_service,
        # extraído para arm_pose_control.py (ver docstring do módulo).
        self._arm_pose = ArmPoseController(self)

        # Fase 3 do pipeline de grasp (plan_trajectory) — extraído para
        # grasp_trajectory.py (ver docstring do módulo).
        self._grasp_trajectory = GraspTrajectoryPlanner(self)

        # Place em cima de outro objeto (pick_and_place) e abertura real do
        # gripper via /joint_states — ver place_planner.py / gripper_state.py.
        self._place = PlacePlanner(self)
        self._surface_place = SurfacePlacer(self)
        # hand z at the last grasp minus the grasped object's bottom (body frame): how far below the hand the held
        # object hangs, for place_on_surface after the base moved (SurfacePlacer). None = no grasp recorded.
        self._held_hang_m: float | None = None
        self._gripper_state = GripperStateMonitor()
        # Pose do hand (TF body→hand) lida ao fim do último execute_grasp.
        self._last_achieved_pose: dict | None = None

        # Localização (aderência do laser ao mapa), relocalização do AMCL e
        # navegação Nav2 com checagem de localização — ver os módulos.
        self._localization = LocalizationMonitor(
            self, ADHERENCE_OK if adherence_ok is None else adherence_ok)
        self._relocalizer = Relocalizer(self, self._localization)
        self._navigator = Navigator(self, self._localization)

    # ------------------------------------------------------------------
    # Inicialização ROS2 (lazy)
    # ------------------------------------------------------------------

    def _init_ros(self) -> None:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor

        if not rclpy.ok():
            rclpy.init()

        self._node = rclpy.create_node(self._node_name)
        self._executor = MultiThreadedExecutor()
        self._executor.add_node(self._node)

        # Publishers
        from geometry_msgs.msg import PoseStamped, Twist
        self._cmd_vel_pub = self._node.create_publisher(Twist, "/cmd_vel", 10)
        self._arm_pose_pub = self._node.create_publisher(PoseStamped, "/arm_pose_commands", 10)

        # Camera subscribers
        #
        # /depth_registered/hand/image (NOT /depth/hand/image) -- confirmed
        # on the real robot (2026-08-11) that raw /depth/hand/image is a
        # DIFFERENT physical sensor/FOV than /camera/hand/image (224x171 vs
        # 640x480, and mapping the depth sensor's own near-cluster into RGB
        # pixel space via gemini_segmentation.py's resolution-ratio rescale
        # landed on the wrong object entirely). /depth_registered/hand/image
        # is already reprojected onto the color camera's exact pixel grid --
        # same 640x480 resolution AND byte-identical camera_info K matrix as
        # /camera/hand/image -- so a segmentation mask's RGB pixel
        # coordinates index directly into it with no rescaling needed.
        from sensor_msgs.msg import CameraInfo, Image
        self._node.create_subscription(Image,      "/camera/hand/image",           self._rgb_cb,   10)
        self._node.create_subscription(Image,      "/depth_registered/hand/image", self._depth_cb, 10)
        self._node.create_subscription(CameraInfo, "/camera/hand/camera_info",     self._info_cb,  10)

        # Gripper Trigger services
        from std_srvs.srv import Trigger
        self._open_gripper_client  = self._node.create_client(Trigger, "/open_gripper")
        self._close_gripper_client = self._node.create_client(Trigger, "/close_gripper")
        self._arm_stow_client      = self._node.create_client(Trigger, "/arm_stow")
        self._arm_carry_client     = self._node.create_client(Trigger, "/arm_carry")
        self._gripper_state.attach(self._node)

        # TF — usado tanto pela leitura de pose do braço (get_arm_pose) quanto,
        # se configurado, pela verificação de grasp via OptiTrack (mesmo
        # buffer/listener reaproveitado, para não duplicar a assinatura em /tf).
        from tf2_ros import Buffer, TransformListener
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self._node)

        if self._optitrack_cfg.ready:
            self._optitrack_verifier = GraspCoMotionVerifier(self._tf_buffer, self._optitrack_cfg)

        self._ros_thread = threading.Thread(
            target=self._executor.spin, daemon=True
        )
        self._ros_thread.start()
        self._ready = True

    def _ensure_ready(self) -> None:
        with self._lock:
            if not self._ready:
                self._init_ros()

    def _ensure_grasp_clients(self) -> None:
        """
        Cria os service clients do grasp_pipeline_interfaces sob demanda.
        Separado de _init_ros para que spot_base funcione mesmo sem o
        pacote grasp_pipeline_interfaces instalado/sourced.
        """
        with self._lock:
            if self._grasp_clients_ready:
                return
            from grasp_pipeline_interfaces.srv import Grasping, Graspnet, TargetPoses, ThreeDSegmentator
            self._seg_client      = self._node.create_client(ThreeDSegmentator, "tree_d_segment_service")
            self._grasp_client    = self._node.create_client(Graspnet,          "contact_graspnet_service")
            self._curobo_client   = self._node.create_client(TargetPoses,       "cu_robo_service")
            self._grasping_client = self._node.create_client(Grasping,         "grasping_service")
            self._grasp_clients_ready = True

    # ------------------------------------------------------------------
    # Camera callbacks
    # ------------------------------------------------------------------

    def _rgb_cb(self, msg: Any) -> None:
        with self._cam_lock:
            self._latest_rgb = msg

    def _depth_cb(self, msg: Any) -> None:
        with self._cam_lock:
            self._latest_depth = msg

    def _info_cb(self, msg: Any) -> None:
        with self._cam_lock:
            self._latest_k_matrix = msg

    def get_camera_jpeg_b64(self, quality: int = 80) -> str | None:
        """
        Codifica o último frame RGB da câmera hand como JPEG base64, para
        verificação visual de tarefa pelo LLM (thesis S3.6.1). Retorna None
        se ainda não houver frame ou o encoding não for suportado — não é
        um erro, apenas "sem imagem disponível ainda".
        """
        self._ensure_ready()
        with self._cam_lock:
            img = self._latest_rgb
        if img is None:
            return None
        return encode_rgb_jpeg_b64(img, quality=quality)

    def camera_status(self) -> str:
        """
        Verifica se os três streams de câmera (rgb, depth, camera_info) estão
        publicando. Extraído de SpotPerceptionTool._camera_status para não
        exigir acesso direto a _cam_lock/_latest_* de fora de SpotService —
        necessário para o cliente HTTP (roboclaw/embodied/spot/ros_link/client.py),
        que só tem acesso ao método público, não aos internals do processo
        remoto.
        """
        self._ensure_ready()
        with self._cam_lock:
            has_rgb   = self._latest_rgb   is not None
            has_depth = self._latest_depth is not None
            has_info  = self._latest_k_matrix is not None

        status = "ok" if all([has_rgb, has_depth, has_info]) else "warning"
        missing = [
            t for t, ok in [("rgb", has_rgb), ("depth", has_depth), ("camera_info", has_info)]
            if not ok
        ]

        return json.dumps({
            "status": status,
            "action": "camera_status",
            "rgb_available":   has_rgb,
            "depth_available": has_depth,
            "camera_info_available": has_info,
            "ready_for_grasp": all([has_rgb, has_depth, has_info]),
            "missing_streams": missing,
            "topics": {
                "rgb":   "/camera/hand/image",
                "depth": "/depth_registered/hand/image",
                "info":  "/camera/hand/camera_info",
            },
        })

    # ------------------------------------------------------------------
    # Pipeline de grasp — 4 fases
    # ------------------------------------------------------------------

    async def segment_object(
        self,
        object_name: str,
        timeout_s: float = 90.0,
    ) -> str:
        """
        Fase 1 — Percepção: segmenta o objeto pelo nome.

        Chama tree_d_segment_service (ThreeDSegmentator).
        Usa a câmera RGB+Depth+CameraInfo mais recente do cache.

        Returns:
            JSON com objects_found e metadados da PointCloud2 segmentada,
            ou status=error se câmera indisponível ou objeto não encontrado.
        """
        self._ensure_ready()
        self._ensure_grasp_clients()

        if not self._seg_client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.TIMEOUT,
                "error": f"tree_d_segment_service não respondeu em {timeout_s}s",
            })

        from grasp_pipeline_interfaces.srv import ThreeDSegmentator
        from std_msgs.msg import String

        # Repete enquanto o Gemini responde sem o objeto (falha do modelo), até
        # _SEGMENTATION_BUDGET_S; só depois disso conta como falha de
        # segmentação. Falha de API (503/quota esgotados no nó: frame_id
        # gemini_unavailable) volta na hora, marcada, pois é infraestrutura e
        # não entra na contagem.
        deadline = time.monotonic() + _SEGMENTATION_BUDGET_S
        queries = _segmentation_queries(object_name)
        attempt = 0
        while True:
            attempt += 1
            query = queries[(attempt - 1) % len(queries)]
            with self._cam_lock:
                rgb   = self._latest_rgb
                depth = self._latest_depth
                k     = self._latest_k_matrix

            if not all([rgb, depth, k]):
                return json.dumps({
                    "status": "error",
                    "failure_category": FailureCategory.IMAGE_CAPTURE,
                    "error": "Dados de câmera não disponíveis. Verifique os tópicos "
                             "/camera/hand/image, /depth_registered/hand/image e "
                             "/camera/hand/camera_info.",
                })

            req = ThreeDSegmentator.Request()
            req.rgb_img   = rgb
            req.depth_img = depth
            req.k_matrix  = k
            name_msg = String()
            name_msg.data = query
            req.object_name = name_msg

            try:
                future = self._seg_client.call_async(req)
                res = await self._await_future(future, timeout_s)
            except asyncio.TimeoutError:
                return json.dumps({
                    "status": "error", "failure_category": FailureCategory.TIMEOUT,
                    "error": "segment_object timed out",
                })

            if res.segmented_points and res.segmented_points.width > 0:
                break
            if res.segmented_points and res.segmented_points.header.frame_id in (
                    _GEMINI_UNAVAILABLE_FRAME_ID, _GEMINI_QUOTA_FRAME_ID):
                return json.dumps({
                    "status": "error",
                    "failure_category": FailureCategory.SEGMENTATION,
                    "gemini_unavailable": True,
                    "error": "Gemini indisponível (API 503/quota esgotados) — falha de "
                             "infraestrutura, não de segmentação.",
                })
            if time.monotonic() >= deadline or attempt >= _SEGMENTATION_MAX_ATTEMPTS:
                return json.dumps({
                    "status": "error",
                    "failure_category": FailureCategory.SEGMENTATION,
                    "error": f"Objeto '{object_name}' não encontrado ou nenhum ponto segmentado "
                             f"({attempt} tentativas).",
                })
            await asyncio.sleep(_SEGMENTATION_RETRY_WAIT_S)

        # Cenário 5a (occluded): a primeira segmentação que acha o objeto sai
        # com parte da nuvem removida (ver occlusion_injection.py)
        cloud = res.segmented_points
        occlusion = self._occlusion_injector.take()
        injected = None
        if occlusion is not None:
            cloud, injected = occlusion.apply(cloud)

        # Guarda internamente para uso na fase seguinte (e o nome, para o frame OptiTrack)
        self._last_segmented_points = cloud
        self._last_segmented_object = object_name

        result = {
            "status": "ok",
            "action": "segment_object",
            "object_name": object_name,
            "points_width": cloud.width,
            "points_height": cloud.height,
            "frame_id": cloud.header.frame_id,
            "segmentation_attempts": attempt,
            "segmentation_query": query,
        }
        if injected is not None:
            result["injected_occlusion"] = injected
        return json.dumps(result)

    async def generate_grasps(self, timeout_s: float = 300.0) -> str:
        """
        Fase 2 — Geração de grasps: Contact GraspNet sobre a PointCloud2.

        Chama contact_graspnet_service (Graspnet).
        Usa a PointCloud2 da última chamada a segment_object().

        Default de 300s (era 15s): contact_graspnet_node pode ter
        debug_mode=true, que abre uma janela de visualização BLOQUEANTE
        (nuvem segmentada + grasps calculados) e só responde ao serviço
        depois que a janela é fechada — um timeout curto no lado do
        cliente cortava a chamada antes de dar tempo de olhar a janela,
        mesmo com o servidor funcionando normalmente (só esperando o
        usuário fechar). Custo zero quando debug_mode=false: a resposta
        chega rápido de qualquer forma, o timeout maior só importa quando
        realmente é usado.

        Returns:
            JSON com n_poses e lista de poses candidatas.
        """
        self._ensure_ready()
        self._ensure_grasp_clients()

        if not hasattr(self, "_last_segmented_points") or self._last_segmented_points is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.GRASP_PROCESSING,
                "error": "Nenhuma PointCloud2 disponível. Execute segment_object() primeiro.",
            })

        if not self._grasp_client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.TIMEOUT,
                "error": f"contact_graspnet_service não respondeu em {timeout_s}s",
            })

        from grasp_pipeline_interfaces.srv import Graspnet
        req = Graspnet.Request()
        req.points = self._last_segmented_points

        try:
            future = self._grasp_client.call_async(req)
            res = await self._await_future(future, timeout_s)
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "generate_grasps timed out",
            })

        if not res.grasp_poses.poses:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.GRASP_PROCESSING,
                "error": "Nenhuma pose de grasp gerada pelo Contact GraspNet.",
            })

        self._last_grasp_poses = res.grasp_poses

        poses_summary = [
            {
                "index": i,
                "position": {
                    "x": round(p.position.x, 4),
                    "y": round(p.position.y, 4),
                    "z": round(p.position.z, 4),
                },
                "orientation": {
                    "x": round(p.orientation.x, 4),
                    "y": round(p.orientation.y, 4),
                    "z": round(p.orientation.z, 4),
                    "w": round(p.orientation.w, 4),
                },
            }
            for i, p in enumerate(res.grasp_poses.poses[:5])  # resume top-5
        ]

        return json.dumps({
            "status": "ok",
            "action": "generate_grasps",
            "n_poses": len(res.grasp_poses.poses),
            "top_poses": poses_summary,
        })

    async def plan_trajectory(self, timeout_s: float = 90.0) -> str:
        """Fase 3 — Planejamento (ver GraspTrajectoryPlanner.plan). cuRobo
        valida alcançabilidade/self-collision entre os top-5 candidatos de
        generate_grasps(); o clamp de segurança contra a mesa via /odometry
        continua aplicado, já que cuRobo roda sem world model da mesa."""
        return await self._grasp_trajectory.plan(timeout_s)

    async def execute_grasp(
        self,
        close_gripper: bool = True,
        timeout_s: float = 45.0,
    ) -> str:
        """
        Fase 4 — Execução: move o braço e fecha o gripper.

        Chama grasping_service (Grasping) com a target_pose do planejamento.
        O nó grasp_action_client publica em /arm_pose_commands e chama
        /open_gripper ou /close_gripper conforme o GripperCommand.

        Args:
            close_gripper: True = fechar gripper (pegar), False = abrir (soltar)
        """
        self._ensure_ready()
        self._ensure_grasp_clients()

        if not hasattr(self, "_last_target_pose") or self._last_target_pose is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.PLANNING,
                "error": "Nenhuma target_pose disponível. Execute plan_trajectory() primeiro.",
            })

        if not self._grasping_client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.TIMEOUT,
                "error": f"grasping_service não respondeu em {timeout_s}s",
            })

        from control_msgs.msg import GripperCommand
        from grasp_pipeline_interfaces.srv import Grasping

        # Só um close consome a injeção do 5a: a soltura do pick_and_place não é o grasp testado.
        injection = self._grasp_offset_injector.take() if close_gripper else None
        req = Grasping.Request()
        req.arm_command = injection.apply(self._last_target_pose) if injection else self._last_target_pose

        g_cmd = GripperCommand()
        g_cmd.position   = 0.0 if close_gripper else 1.0
        g_cmd.max_effort = 10.0
        req.gripper_command = g_cmd
        self._last_gripper_position = g_cmd.position

        action_category = FailureCategory.GRASP if close_gripper else FailureCategory.PLACE

        try:
            future = self._grasping_client.call_async(req)
            res = await self._await_future(future, timeout_s)
        except asyncio.TimeoutError:
            res = None

        # Pose alcançada lida em sucesso E em falha: grasping_service só
        # devolve success com o hand já dentro de 2cm/0.35rad do alvo, então
        # medir só nos sucessos truncaria E_pos/E_rot nessas tolerâncias.
        self._last_achieved_pose = await self._arm_pose.get_pose()
        achieved = {"achieved_pose": self._last_achieved_pose}
        if injection:
            achieved["injected_offset"] = injection.record(req.arm_command)

        if res is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "execute_grasp timed out", **achieved,
            })

        if not res.success:
            # A leitura do gripper vai junto também na falha: sem ela o agente
            # (trial S3 91) tomou "segurando algo" de episódios antigos como
            # resultado deste close.
            return json.dumps({
                "status": "error",
                "failure_category": action_category,
                "error": "Execução falhou — verifique o arm controller e o gripper.",
                **achieved,
                **(self._gripper_state.holding_check() if close_gripper else {}),
            })

        held = self._gripper_state.holding_check() if close_gripper else {}
        self._held_hang_m = None
        if close_gripper and held.get("holding_object") is True and self._last_achieved_pose:
            self._held_hang_m = self._grasped_object_hang(self._last_achieved_pose["z"])
        return json.dumps({
            "status": "ok",
            "action": "execute_grasp",
            "gripper": "closed" if close_gripper else "open",
            **achieved,
            **held,
        })

    def _grasped_object_hang(self, hand_z: float) -> float | None:
        """hand_z - bottom of the last segmented cloud (the object just grasped), both in body; None if unknown."""
        try:
            from rclpy.time import Time
            frame = self._last_segmented_points.header.frame_id
            transform = self._tf_buffer.lookup_transform("body", frame, Time())
            extent = self._grasp_trajectory.cloud_z_extent_body(transform)
        except Exception:
            return None
        return None if extent is None else hand_z - extent[0]

    async def place_on_surface(self, surface: str = "table", clearance_m: float = 0.03,
                               timeout_s: float = 35.0) -> str:
        """Solta o objeto segurado sobre a mesa/o chão em frente ao robô (ver SurfacePlacer)."""
        self._ensure_ready()
        return await self._surface_place.place(surface, clearance_m, timeout_s)

    def capture_place_target(self, target_name: str) -> str:
        """Fixa os candidatos/altura do alvo do place (ver PlacePlanner)."""
        return self._place.capture_target(target_name)

    def check_stack(self, object_name: str) -> str:
        """Confere, pela nuvem segmentada, se o objeto ficou sobre o alvo (ver PlacePlanner)."""
        return self._place.check_stack(object_name)

    def capture_held_object(self) -> str:
        """Fixa a base do objeto a pegar, antes do pick (ver PlacePlanner)."""
        return self._place.capture_held()

    async def plan_place(self, clearance_m: float = 0.03, timeout_s: float = 90.0) -> str:
        """Planeja o place sobre o alvo capturado, a partir da altura do hand
        no último grasp (ver PlacePlanner.plan)."""
        if self._last_achieved_pose is None:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.PLANNING,
                "error": "Pose do grasp desconhecida — execute_grasp não leu o TF body→hand.",
            })
        return await self._place.plan(self._last_achieved_pose["z"], clearance_m, timeout_s)

    async def move_to_home(self, timeout_s: float = 35.0) -> str:
        """Move o braço para a home (ver ArmPoseController.move_to_home)."""
        return await self._arm_pose.move_to_home(timeout_s)

    async def open_gripper(self, timeout_s: float = 5.0) -> str:
        """Abre o gripper via /open_gripper (std_srvs/Trigger)."""
        self._ensure_ready()
        self._last_gripper_position = 1.0
        return await self._call_trigger(
            self._open_gripper_client, "open_gripper", timeout_s, FailureCategory.PLACE)

    async def reset_arm_posture(self, holding: bool, timeout_s: float = 20.0) -> str:
        """Leva o braço a uma postura fixa de juntas do driver: o carry do Spot
        se a garra segura algo, senão o stow. Zera a configuração do punho
        quando um comando cartesiano fica preso (ver ArmPoseController.move_to_home)."""
        self._ensure_ready()
        if holding:
            return await self._call_trigger(
                self._arm_carry_client, "arm_carry", timeout_s, FailureCategory.PLANNING)
        return await self._call_trigger(
            self._arm_stow_client, "arm_stow", timeout_s, FailureCategory.PLANNING)

    async def close_gripper(self, timeout_s: float = 5.0) -> str:
        """Fecha o gripper via /close_gripper (std_srvs/Trigger)."""
        self._ensure_ready()
        self._last_gripper_position = 0.0
        return await self._call_trigger(
            self._close_gripper_client, "close_gripper", timeout_s, FailureCategory.GRASP)

    # ------------------------------------------------------------------
    # Base móvel
    # ------------------------------------------------------------------

    async def move_forward(self, distance_m: float = 1.0) -> str:
        return await self._move_linear(vx=+abs(distance_m))

    async def move_backward(self, distance_m: float = 1.0) -> str:
        return await self._move_linear(vx=-abs(distance_m))

    async def move_left(self, distance_m: float = 1.0) -> str:
        return await self._move_linear(vy=+abs(distance_m))

    async def move_right(self, distance_m: float = 1.0) -> str:
        return await self._move_linear(vy=-abs(distance_m))

    async def rotate(self, angle_deg: float) -> str:
        import math
        self._ensure_ready()
        blocked = await self._navigator.motion_block()
        if blocked is not None:
            return blocked
        from geometry_msgs.msg import Twist
        omega = 0.5
        angle_rad = math.radians(angle_deg)
        dur = abs(angle_rad) / omega
        twist = Twist()
        twist.angular.z = math.copysign(omega, angle_rad)
        await self._publish_for(self._cmd_vel_pub, twist, dur)
        direction = "left (CCW)" if angle_deg > 0 else "right (CW)"
        return json.dumps({"status": "ok", "action": "rotate",
                           "angle_deg": angle_deg, "direction": direction,
                           "duration_s": round(dur, 2)})

    async def navigate_to_pose(self, x: float, y: float, yaw_deg: float = 0.0,
                                frame_id: str = "map", timeout_s: float = 60.0) -> str:
        """Navega via Nav2 (ver navigation.Navigator)."""
        return await self._navigator.navigate_to_pose(x, y, yaw_deg, frame_id, timeout_s)

    async def localization_status(self) -> dict:
        """Aderência do laser ao mapa + veredito ok/degraded (ver LocalizationMonitor)."""
        return await self._localization.status()

    async def relocalize(self, method: str = "auto", x: float | None = None,
                         y: float | None = None, yaw_deg: float | None = None) -> dict:
        """Relocaliza o AMCL e verifica o resultado (ver relocalizer.Relocalizer)."""
        return await self._relocalizer.relocalize(method, x, y, yaw_deg)

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    async def _move_linear(self, vx: float = 0.0, vy: float = 0.0) -> str:
        self._ensure_ready()

        blocked = await self._navigator.motion_block()
        if blocked is not None:
            return blocked

        if self._safety_bounds.ready:
            blocked = await self._check_linear_move_geofence(vx, vy)
            if blocked is not None:
                return blocked

        try:
            from geometry_msgs.msg import Twist
        except ImportError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "geometry_msgs não disponível",
            })

        speed = 0.5
        dist  = abs(vx) or abs(vy)
        dur   = dist / speed if dist else 0.0
        twist = Twist()
        if dist:
            twist.linear.x = vx / dist * speed
            twist.linear.y = vy / dist * speed
        await self._publish_for(self._cmd_vel_pub, twist, dur)
        direction = ("forward" if vx > 0 else "backward" if vx < 0
                     else "left" if vy > 0 else "right")
        return json.dumps({"status": "ok", "action": f"move_{direction}",
                           "distance_m": dist, "duration_s": round(dur, 2)})

    async def _check_linear_move_geofence(self, vx: float, vy: float) -> str | None:
        """Checa um deslocamento relativo (vx, vy, referencial do robô)
        contra o geofence, projetando a posição final a partir do pose
        atual (TF map → body). Retorna a resposta JSON de erro se deve bloquear,
        ou None se pode prosseguir.

        Só chamado quando `self._safety_bounds.ready` — diferente do
        fail-open em configuração malformada/ausente (SafetyBounds.ready),
        aqui a política é fail-CLOSED: se o geofence está configurado mas o
        pose atual não pôde ser confirmado (odom indisponível/timeout), o
        movimento é recusado por precaução, em vez de prosseguir sem
        verificação — o oposto do fail-open em SafetyBounds.check(), porque
        aqui o mecanismo existe e o usuário pediu a garantia; um pose
        desconhecido não é motivo para pular a checagem que ele configurou.
        """
        pose = await self.get_current_pose()
        if pose is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.TIMEOUT,
                "error": (
                    "Geofence de segurança ativo, mas não foi possível confirmar "
                    "a posição atual via TF map → body — movimento recusado por "
                    "precaução (não é possível verificar se ficaria fora dos "
                    "limites)."
                ),
            })

        proj_x, proj_y = project_local_displacement(
            pose["x"], pose["y"], pose.get("yaw_deg", 0.0), vx, vy,
        )
        in_bounds, reason = self._safety_bounds.check(proj_x, proj_y)
        if not in_bounds:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.OUT_OF_BOUNDS,
                "error": f"Movimento bloqueado pelo geofence de segurança: {reason}",
            })
        return None

    async def get_current_pose(self) -> dict | None:
        """Lê o pose atual da base no frame map via TF (map → body) — o
        mesmo frame em que navigate_to_pose envia alvos ao Nav2 e em que o
        geofence é definido. Retorna None se a transform ainda não estiver
        disponível (localização não publicando) — não é um erro, é
        "posição desconhecida agora".

        Não usar /odometry aqui: o driver do Spot publica esse tópico no
        frame 'vision' (odometria visual do robô), com origem própria e
        deriva — um lugar salvo a partir dele e depois enviado ao Nav2 com
        frame_id='map' leva o robô a outro ponto.

        Usado tanto por spot_location(save_current_as) (via
        SpotLocationTool, que delega aqui em vez de acessar self._node
        diretamente) quanto pelo geofence de segurança para checar
        movimentos relativos (_check_linear_move_geofence).
        """
        self._ensure_ready()
        from rclpy.time import Time
        from tf2_ros import ConnectivityException, ExtrapolationException, LookupException

        try:
            transform = self._tf_buffer.lookup_transform(_MAP_FRAME, _BASE_FRAME, Time())
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None

        t = transform.transform.translation
        q = transform.transform.rotation
        _, _, yaw_deg = quat_to_euler_deg(q.x, q.y, q.z, q.w)
        return {"x": round(t.x, 3), "y": round(t.y, 3), "yaw_deg": round(yaw_deg, 1)}

    async def _await_future(self, future: Any, timeout_s: float) -> Any:
        """
        Aguarda um rclpy.task.Future (resolvido pela thread do executor) a
        partir do event loop asyncio da thread principal.

        asyncio.wrap_future() exige um concurrent.futures.Future — um
        rclpy.task.Future não é compatível — por isso a ponte manual via
        add_done_callback + call_soon_threadsafe.
        """
        loop = asyncio.get_running_loop()
        aio_future: asyncio.Future = loop.create_future()

        def _resolve(f: Any) -> None:
            if aio_future.cancelled():
                return
            exc = f.exception()
            if exc is not None:
                aio_future.set_exception(exc)
            else:
                aio_future.set_result(f.result())

        future.add_done_callback(lambda f: loop.call_soon_threadsafe(_resolve, f))
        return await asyncio.wait_for(aio_future, timeout=timeout_s)

    async def _publish_for(self, publisher: Any, msg: Any, duration_s: float) -> None:
        hz = 10
        steps = max(1, int(duration_s * hz))
        for _ in range(steps):
            publisher.publish(msg)
            await asyncio.sleep(1.0 / hz)
        from geometry_msgs.msg import Twist
        if isinstance(msg, Twist):
            publisher.publish(Twist())

    async def _call_trigger(self, client: Any, label: str, timeout_s: float,
                             category: str) -> str:
        if not client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": f"{label} service não disponível",
            })
        from std_srvs.srv import Trigger
        try:
            future = client.call_async(Trigger.Request())
            res = await self._await_future(future, timeout_s)
            return json.dumps({
                "status": "ok" if res.success else "error",
                "action": label,
                **({"failure_category": category, "error": res.message}
                   if not res.success else {"message": res.message}),
            })
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": f"{label} timed out",
            })

    def shutdown(self) -> None:
        if self._executor:
            self._executor.shutdown()
        if self._node:
            self._node.destroy_node()

    # ------------------------------------------------------------------
    # Pose do braço — ver arm_pose_control.ArmPoseController
    # ------------------------------------------------------------------
    # Lógica completa extraída para arm_pose_control.py (limite de 1000
    # linhas por arquivo); os métodos abaixo só delegam para self._arm_pose,
    # mantendo a superfície pública de SpotService inalterada.

    async def move_arm_to_observe(self, surface: str = "table", timeout_s: float = 35.0) -> str:
        """Move o braço para a pose de observação (ver ArmPoseController.move_to_observe)."""
        return await self._arm_pose.move_to_observe(surface=surface, timeout_s=timeout_s)

    async def move_arm_to_carry(self, timeout_s: float = 35.0) -> str:
        """Move o braço para a pose de carry (ver ArmPoseController.move_to_carry)."""
        return await self._arm_pose.move_to_carry(timeout_s)

    def gripper_state(self) -> dict:
        """Leitura atual da abertura do gripper (arm_f1x, ver GripperStateMonitor):
        {gripper_position_rad, holding_object, gripper_state}."""
        return self._gripper_state.holding_check()

    async def get_arm_pose(self) -> dict | None:
        """Lê a pose atual do end-effector via TF (ver ArmPoseController.get_pose)."""
        return await self._arm_pose.get_pose()

    async def arm_go_to_pose(
        self,
        x: float,
        y: float,
        z: float,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        frame_id: str = "body",
        timeout_s: float = 35.0,
    ) -> str:
        """Move o end-effector para uma pose absoluta (ver ArmPoseController.go_to_pose).
        Referenciado por spot.eap.reset_sequence em spot_manifest.json."""
        return await self._arm_pose.go_to_pose(
            x, y, z, roll_deg, pitch_deg, yaw_deg, frame_id, timeout_s)

    async def arm_move_cartesian(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        timeout_s: float = 35.0,
    ) -> str:
        """Desloca o end-effector relativo à pose atual (ver ArmPoseController.move_cartesian)."""
        return await self._arm_pose.move_cartesian(dx, dy, dz, timeout_s)

    async def arm_rotate_ee(
        self,
        droll_deg: float = 0.0,
        dpitch_deg: float = 0.0,
        dyaw_deg: float = 0.0,
        timeout_s: float = 35.0,
    ) -> str:
        """Gira o end-effector relativo à sua orientação atual (ver ArmPoseController.rotate_ee)."""
        return await self._arm_pose.rotate_ee(droll_deg, dpitch_deg, dyaw_deg, timeout_s)

    # ------------------------------------------------------------------
    # Verificação de grasp via OptiTrack
    # ------------------------------------------------------------------

    @property
    def optitrack_ready(self) -> bool:
        """True se gripper_frame/object_frame estão configurados em spot_manifest.json."""
        return self._optitrack_cfg.ready

    @property
    def optitrack_max_retries(self) -> int:
        return self._optitrack_cfg.max_pipeline_retries

    async def verify_grasp_optitrack(self) -> str:
        """
        Confirma um grasp via co-movimento rígido dos marcadores OptiTrack
        do gripper e do objeto: mede a translação relativa gripper→objeto,
        sobe a garra 15 cm na vertical, mede de novo, e verifica se o drift ficou
        dentro da tolerância configurada.

        Requer optitrack_ready=True — o chamador (spot_arm) normalmente já
        checa isso antes de invocar, mas o método também se protege contra
        uso indevido em vez de estourar um AttributeError opaco.
        """
        self._ensure_ready()
        cfg = self._optitrack_cfg
        verifier = self._optitrack_verifier

        if verifier is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.IMAGE_CAPTURE,
                "error": (
                    "OptiTrack não configurado (gripper_frame/object_frame "
                    "vazios ou enabled=false em spot_manifest.json)."
                ),
            })

        # Frame do objeto pedido na última segmentação (object_frames do manifest)
        object_frame = cfg.frame_for(self._last_segmented_object)
        before = verifier.lookup_relative_translation(object_frame)
        if before is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.IMAGE_CAPTURE,
                "error": (
                    f"OptiTrack: transform {cfg.gripper_frame} -> {object_frame} "
                    "indisponível antes do lift."
                ),
            })

        # Lift vertical, sem girar a garra (era move_arm_to_carry até 2026-10-13: a rotação da
        # garra para a horizontal derrubava o objeto pego pela ponta dos dedos -- ver
        # tools.py _POST_GRASP_LIFT_M, o mesmo lift na condição sem verificação).
        lift_result = await self._arm_pose.move_cartesian(dz=_OPTITRACK_LIFT_M)
        if json.loads(lift_result).get("status") != "ok":
            return lift_result

        await asyncio.sleep(cfg.settle_time_s)

        after = verifier.lookup_relative_translation(object_frame)
        if after is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.IMAGE_CAPTURE,
                "error": (
                    f"OptiTrack: transform {cfg.gripper_frame} -> {object_frame} "
                    "perdido após o lift."
                ),
            })

        co_motion, drift_m = verifier.check(before, after)
        if not co_motion:
            return json.dumps({
                "status": "error",
                "action": "verify_grasp_optitrack",
                "failure_category": FailureCategory.GRASP,
                "object_frame": object_frame,
                "drift_m": drift_m,
                "tolerance_m": cfg.position_tolerance_m,
                "error": (
                    f"Objeto não acompanhou o gripper (drift {drift_m}m > "
                    f"tolerância {cfg.position_tolerance_m}m) — grasp "
                    "provavelmente falhou ou o objeto escorregou."
                ),
            })

        return json.dumps({
            "status": "ok",
            "action": "verify_grasp_optitrack",
            "co_motion": True,
            "object_frame": object_frame,
            "drift_m": drift_m,
            "tolerance_m": cfg.position_tolerance_m,
        })
