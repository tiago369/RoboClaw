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
import json
import threading
from typing import Any

from roboclaw.embodied.spot.arm_pose_control import ArmPoseController
from roboclaw.embodied.spot.grasp_trajectory import GraspTrajectoryPlanner
from roboclaw.embodied.spot.failures import FailureCategory
from roboclaw.embodied.spot.image_encoding import encode_rgb_jpeg_b64
from roboclaw.embodied.spot.optitrack import GraspCoMotionVerifier, OptiTrackConfig
from roboclaw.embodied.spot.safety_guard import SafetyBounds, project_local_displacement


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

        # Último estado de gripper comandado (0.0 fechado .. 1.0 aberto).
        # Preservado nos deslocamentos/rotações relativas do braço (arm_move_cartesian,
        # arm_rotate_ee) para que um nudge de posição não mexa no gripper —
        # grasping_service exige um GripperCommand em toda chamada, então algo
        # precisa ser reenviado; reenviar o último valor é o equivalente a "não mexer".
        self._last_gripper_position: float = 1.0

        # Pose do braço — leitura via TF e comando via grasping_service,
        # extraído para arm_pose_control.py (ver docstring do módulo).
        self._arm_pose = ArmPoseController(self)

        # Fase 3 do pipeline de grasp (plan_trajectory) — extraído para
        # grasp_trajectory.py (ver docstring do módulo).
        self._grasp_trajectory = GraspTrajectoryPlanner(self)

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
        timeout_s: float = 10.0,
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

        if not self._seg_client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.TIMEOUT,
                "error": f"tree_d_segment_service não respondeu em {timeout_s}s",
            })

        from grasp_pipeline_interfaces.srv import ThreeDSegmentator
        from std_msgs.msg import String
        req = ThreeDSegmentator.Request()
        req.rgb_img   = rgb
        req.depth_img = depth
        req.k_matrix  = k
        name_msg = String()
        name_msg.data = object_name
        req.object_name = name_msg

        try:
            future = self._seg_client.call_async(req)
            res = await self._await_future(future, timeout_s)
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "segment_object timed out",
            })

        if not res.segmented_points or res.segmented_points.width == 0:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.SEGMENTATION,
                "error": f"Objeto '{object_name}' não encontrado ou nenhum ponto segmentado.",
            })

        # Guarda internamente para uso na fase seguinte
        self._last_segmented_points = res.segmented_points

        return json.dumps({
            "status": "ok",
            "action": "segment_object",
            "object_name": object_name,
            "points_width": res.segmented_points.width,
            "points_height": res.segmented_points.height,
            "frame_id": res.segmented_points.header.frame_id,
        })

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
        timeout_s: float = 35.0,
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

        req = Grasping.Request()
        req.arm_command = self._last_target_pose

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
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "execute_grasp timed out",
            })

        if not res.success:
            return json.dumps({
                "status": "error",
                "failure_category": action_category,
                "error": "Execução falhou — verifique o arm controller e o gripper.",
            })

        return json.dumps({
            "status": "ok",
            "action": "execute_grasp",
            "gripper": "closed" if close_gripper else "open",
        })

    async def move_to_home(self, timeout_s: float = 35.0) -> str:
        """
        Move braço para a pose home e abre o gripper.
        Usa grasping_service com a home pose hardcoded do state_machine_node.
        """
        self._ensure_ready()
        self._ensure_grasp_clients()

        if not self._grasping_client.wait_for_service(timeout_sec=timeout_s):
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "grasping_service indisponível",
            })

        from control_msgs.msg import GripperCommand
        from geometry_msgs.msg import PoseStamped
        from grasp_pipeline_interfaces.srv import Grasping
        from roboclaw.embodied.spot.orientation import euler_deg_to_quat

        # Updated from the "test_arm" saved pose — a low, downward-aimed
        # position that keeps the box in the hand camera's view, rather than
        # the arm's original 0.5/0.5 upright default.
        home_qx, home_qy, home_qz, home_qw = euler_deg_to_quat(117.4, 88.8, 117.4)

        home = PoseStamped()
        home.header.frame_id = "body"
        home.pose.position.x = 0.703
        home.pose.position.y = -0.0002
        home.pose.position.z = 0.199
        home.pose.orientation.x = home_qx
        home.pose.orientation.y = home_qy
        home.pose.orientation.z = home_qz
        home.pose.orientation.w = home_qw

        req = Grasping.Request()
        req.arm_command = home
        g_cmd = GripperCommand()
        g_cmd.position   = 1.0   # aberto
        g_cmd.max_effort = 10.0
        req.gripper_command = g_cmd
        self._last_gripper_position = g_cmd.position

        try:
            future = self._grasping_client.call_async(req)
            res = await self._await_future(future, timeout_s)
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "move_to_home timed out",
            })

        return json.dumps({
            "status": "ok" if res.success else "error",
            "action": "move_to_home",
            **({"failure_category": FailureCategory.PLANNING,
                "error": "Falha ao mover para home"} if not res.success else {}),
        })

    async def open_gripper(self, timeout_s: float = 5.0) -> str:
        """Abre o gripper via /open_gripper (std_srvs/Trigger)."""
        self._ensure_ready()
        self._last_gripper_position = 1.0
        return await self._call_trigger(
            self._open_gripper_client, "open_gripper", timeout_s, FailureCategory.PLACE)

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
        self._ensure_ready()

        in_bounds, reason = self._safety_bounds.check(x, y)
        if not in_bounds:
            return json.dumps({
                "status": "error",
                "action": "navigate_to_pose",
                "failure_category": FailureCategory.OUT_OF_BOUNDS,
                "error": f"Navegação bloqueada pelo geofence de segurança: {reason}",
            })

        import math
        try:
            from nav2_msgs.action import NavigateToPose as Nav2Goal
            from rclpy.action import ActionClient
        except ImportError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "nav2_msgs não disponível",
            })

        client = ActionClient(self._node, Nav2Goal, "/navigate_to_pose")
        if not client.wait_for_server(timeout_sec=5.0):
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": "Nav2 não disponível",
            })

        goal = Nav2Goal.Goal()
        goal.pose.header.frame_id = frame_id
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        half = math.radians(yaw_deg) / 2.0
        goal.pose.pose.orientation.z = math.sin(half)
        goal.pose.pose.orientation.w = math.cos(half)

        try:
            future = client.send_goal_async(goal)
            await self._await_future(future, timeout_s)
        except asyncio.TimeoutError:
            return json.dumps({
                "status": "error", "failure_category": FailureCategory.TIMEOUT,
                "error": f"Navegação timeout após {timeout_s}s",
            })

        return json.dumps({"status": "ok", "action": "navigate_to_pose",
                           "target": {"x": x, "y": y, "yaw_deg": yaw_deg}})

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    async def _move_linear(self, vx: float = 0.0, vy: float = 0.0) -> str:
        self._ensure_ready()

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
        atual via odom. Retorna a resposta JSON de erro se deve bloquear,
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
                    "a posição atual via /odometry — movimento recusado por "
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
        """Lê a posição atual do robô via /odometry (uma leitura pontual, não
        um estado mantido continuamente). Retorna None se indisponível
        dentro do timeout (odom não publicando ainda) ou se nav_msgs não
        está instalado — não é um erro, é "posição desconhecida agora".

        Usado tanto por spot_location(save_current_as) (via
        SpotLocationTool, que delega aqui em vez de acessar self._node
        diretamente) quanto pelo geofence de segurança para checar
        movimentos relativos (_check_linear_move_geofence).
        """
        self._ensure_ready()
        try:
            from nav_msgs.msg import Odometry
        except ImportError:
            return None

        result: dict | None = None
        done = asyncio.Event()

        def _odom_cb(msg: Any) -> None:
            nonlocal result
            import math
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            yaw = math.degrees(
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
            )
            result = {"x": round(p.x, 3), "y": round(p.y, 3), "yaw_deg": round(yaw, 1)}
            done.set()

        sub = self._node.create_subscription(Odometry, "/odometry", _odom_cb, 1)
        try:
            await asyncio.wait_for(done.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            pass
        finally:
            self._node.destroy_subscription(sub)

        return result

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
        executa um carry (lift), mede de novo, e verifica se o drift ficou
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

        before = verifier.lookup_relative_translation()
        if before is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.IMAGE_CAPTURE,
                "error": (
                    f"OptiTrack: transform {cfg.gripper_frame} -> {cfg.object_frame} "
                    "indisponível antes do lift."
                ),
            })

        lift_result = await self.move_arm_to_carry()
        if json.loads(lift_result).get("status") != "ok":
            return lift_result

        await asyncio.sleep(cfg.settle_time_s)

        after = verifier.lookup_relative_translation()
        if after is None:
            return json.dumps({
                "status": "error",
                "failure_category": FailureCategory.IMAGE_CAPTURE,
                "error": (
                    f"OptiTrack: transform {cfg.gripper_frame} -> {cfg.object_frame} "
                    "perdido após o lift."
                ),
            })

        co_motion, drift_m = verifier.check(before, after)
        if not co_motion:
            return json.dumps({
                "status": "error",
                "action": "verify_grasp_optitrack",
                "failure_category": FailureCategory.GRASP,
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
            "drift_m": drift_m,
            "tolerance_m": cfg.position_tolerance_m,
        })
