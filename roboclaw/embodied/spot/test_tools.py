"""
test_tools.py — testes isolados sem ROS2, sem hardware.
cd RoboClaw && python roboclaw/embodied/spot/test_tools.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import types

_HERE = os.path.abspath(os.path.dirname(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "../../.."))
if _ROOT not in sys.path: sys.path.insert(0, _ROOT)

for _n in ("roboclaw.agent", "roboclaw.agent.tools", "roboclaw.agent.tools.base"):
    _s = types.ModuleType(_n); _s.__path__ = []; sys.modules[_n] = _s

# Stub da classe Tool
class _Tool:
    @property
    def name(self): return ""
    @property
    def description(self): return ""
    @property
    def parameters(self): return {}
    async def execute(self, **kwargs): return ""
    def to_schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": self.parameters}}

sys.modules["roboclaw.agent.tools.base"].Tool = _Tool


# ---------------------------------------------------------------------------
# Mock do SpotService — simula grasp_pipeline sem ROS2
# ---------------------------------------------------------------------------

class MockSpotService:
    def __init__(
        self,
        fail_at: str | None = None,
        optitrack_ready: bool = False,
        optitrack_max_retries: int = 2,
        optitrack_fail_times: int = 0,
        holding_object: bool | None = None,
        grasps_fail_times: int = 0,
        holding_after_lift: list[bool] | None = None,
    ):
        """
        fail_at: nome da fase que deve falhar (para testes de erro).
        Também aceita "optitrack_verify" para falhar verify_grasp_optitrack
        em toda tentativa (falha persistente).

        optitrack_fail_times: número de chamadas a verify_grasp_optitrack
        que devem falhar antes de passar a confirmar sucesso — simula uma
        verificação que só confirma depois de N retries do pipeline.

        holding_after_lift: leituras sucessivas de gripper_state() (a releitura
        depois do lift); None = a garra segue como no close (holding_object).
        """
        self._fail_at = fail_at
        self._grasps_fail_times = grasps_fail_times
        self._last_segmented_points = object()  # truthy
        self._last_grasp_poses = object()
        self._last_target_pose = object()
        self._cam_lock = __import__("threading").Lock()
        self._latest_rgb   = object()  # câmeras disponíveis por padrão
        self._latest_depth = object()
        self._latest_k_matrix = object()
        self.calls: list[str] = []

        self.optitrack_ready = optitrack_ready
        self.optitrack_max_retries = optitrack_max_retries
        self._optitrack_fail_remaining = optitrack_fail_times
        self._holding_object = holding_object
        self._holding_after_lift = list(holding_after_lift or [])

        self.pending_scene_verification: str | None = None
        self.pending_grasp_verification: str | None = None
        self.object_not_found: str | None = None
        self.failed_grasp: str | None = None

    def _ensure_ready(self): pass

    def get_camera_jpeg_b64(self, quality: int = 80) -> str | None:
        if self._fail_at == "camera_capture":
            return None
        return "ZmFrZS1qcGVn"  # base64("fake-jpeg")

    def camera_status(self) -> str:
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
                "rgb":   "/camera/hand/image_raw",
                "depth": "/depth/hand/image_raw",
                "info":  "/camera/hand/camera_info",
            },
        })

    async def segment_object(self, object_name: str, timeout_s: float = 10.0) -> str:
        self.calls.append("segment_object")
        if self._fail_at == "segment":
            return json.dumps({"status": "error", "error": "objeto não encontrado"})
        return json.dumps({"status": "ok", "action": "segment_object",
                           "object_name": object_name, "points_width": 1024,
                           "points_height": 1, "frame_id": "body"})

    async def generate_grasps(self, timeout_s: float = 15.0) -> str:
        self.calls.append("generate_grasps")
        if self._grasps_fail_times > 0:
            self._grasps_fail_times -= 1
            return json.dumps({"status": "error", "error": "nenhuma pose gerada"})
        if self._fail_at == "grasps":
            return json.dumps({"status": "error", "error": "nenhuma pose gerada"})
        return json.dumps({"status": "ok", "action": "generate_grasps",
                           "n_poses": 5, "top_poses": [
                               {"index": 0, "position": {"x": 0.6, "y": 0.0, "z": 0.2},
                                "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}},
                           ]})

    async def plan_trajectory(self, timeout_s: float = 20.0) -> str:
        self.calls.append("plan_trajectory")
        if self._fail_at == "plan":
            return json.dumps({"status": "error", "error": "cuRobo falhou"})
        return json.dumps({"status": "ok", "action": "plan_trajectory",
                           "target_pose": {"frame_id": "body",
                                           "position": {"x": 0.6, "y": 0.0, "z": 0.2},
                                           "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}})

    async def execute_grasp(self, close_gripper: bool = True, timeout_s: float = 30.0) -> str:
        self.calls.append("execute_grasp")
        if self._fail_at == "execute":
            return json.dumps({"status": "error", "error": "arm motion failed"})
        gripper = {}
        if close_gripper and self._holding_object is not None:
            gripper = {"holding_object": self._holding_object,
                       "gripper_position_rad": -0.45 if self._holding_object else -0.01,
                       "gripper_state": "holding" if self._holding_object else "closed_empty"}
        return json.dumps({"status": "ok", "action": "execute_grasp",
                           "gripper": "closed" if close_gripper else "open", **gripper})

    def capture_place_target(self, target_name: str) -> str:
        self.calls.append("capture_place_target")
        return json.dumps({"status": "ok", "action": "capture_place_target",
                           "target_name": target_name, "n_candidates": 5,
                           "target_bottom_z": -0.3, "target_top_z": -0.2})

    def check_stack(self, object_name: str) -> str:
        self.calls.append("check_stack")
        if self._fail_at == "stack":
            return json.dumps({"status": "error", "action": "check_stack", "rise_m": 0.002,
                               "error": f"'{object_name}' não ficou sobre o alvo"})
        return json.dumps({"status": "ok", "action": "check_stack", "rise_m": 0.055})

    def capture_held_object(self) -> str:
        self.calls.append("capture_held_object")
        return json.dumps({"status": "ok", "action": "capture_held_object",
                           "held_bottom_z": -0.3, "held_top_z": -0.25})

    async def arm_move_cartesian(self, dx=0.0, dy=0.0, dz=0.0, timeout_s=35.0) -> str:
        self.calls.append("arm_move_cartesian")
        return json.dumps({"status": "ok", "action": "arm_move_cartesian"})

    async def plan_place(self, clearance_m: float = 0.03, timeout_s: float = 90.0) -> str:
        self.calls.append("plan_place")
        if self._fail_at == "plan_place":
            return json.dumps({"status": "error", "error": "cuRobo falhou"})
        return json.dumps({"status": "ok", "action": "plan_place",
                           "target_pose": {"frame_id": "body",
                                           "position": {"x": 0.7, "y": 0.1, "z": 0.1},
                                           "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}})

    async def move_to_home(self, timeout_s: float = 20.0) -> str:
        self.calls.append("move_to_home")
        return json.dumps({"status": "ok", "action": "move_to_home"})

    async def move_arm_to_carry(self, timeout_s: float = 35.0) -> str:
        self.calls.append("move_arm_to_carry")
        return json.dumps({"status": "ok", "action": "move_arm_to_carry"})

    async def gripper_state(self) -> dict:
        self.calls.append("gripper_state")
        held = self._holding_after_lift.pop(0) if self._holding_after_lift else self._holding_object
        return {"holding_object": held, "gripper_position_rad": -0.45 if held else -0.01,
                "gripper_state": "holding" if held else "closed_empty"}

    async def verify_grasp_optitrack(self) -> str:
        self.calls.append("verify_grasp_optitrack")
        should_fail = self._fail_at == "optitrack_verify" or self._optitrack_fail_remaining > 0
        if should_fail:
            self._optitrack_fail_remaining = max(0, self._optitrack_fail_remaining - 1)
            return json.dumps({
                "status": "error", "failure_category": "grasp",
                "drift_m": 0.12, "tolerance_m": 0.03,
                "error": "objeto não acompanhou o gripper",
            })
        return json.dumps({"status": "ok", "action": "verify_grasp_optitrack",
                           "co_motion": True, "drift_m": 0.01, "tolerance_m": 0.03})

    async def open_gripper(self, timeout_s: float = 5.0) -> str:
        self.calls.append("open_gripper")
        return json.dumps({"status": "ok", "action": "open_gripper", "message": "gripper opened"})

    async def close_gripper(self, timeout_s: float = 5.0) -> str:
        self.calls.append("close_gripper")
        return json.dumps({"status": "ok", "action": "close_gripper", "message": "gripper closed"})

    async def move_forward(self, distance_m: float = 1.0) -> str:
        self.calls.append("move_forward")
        return json.dumps({"status": "ok", "action": "move_forward",
                           "distance_m": distance_m, "duration_s": round(distance_m/0.5, 2)})

    async def move_backward(self, distance_m: float = 1.0) -> str:
        self.calls.append("move_backward")
        return json.dumps({"status": "ok", "action": "move_backward",
                           "distance_m": distance_m, "duration_s": round(distance_m/0.5, 2)})

    async def move_left(self, distance_m: float = 1.0) -> str:
        self.calls.append("move_left")
        return json.dumps({"status": "ok", "action": "move_left",
                           "distance_m": distance_m, "duration_s": round(distance_m/0.5, 2)})

    async def move_right(self, distance_m: float = 1.0) -> str:
        self.calls.append("move_right")
        return json.dumps({"status": "ok", "action": "move_right",
                           "distance_m": distance_m, "duration_s": round(distance_m/0.5, 2)})

    async def rotate(self, angle_deg: float) -> str:
        self.calls.append("rotate")
        direction = "left (CCW)" if angle_deg > 0 else "right (CW)"
        return json.dumps({"status": "ok", "action": "rotate",
                           "angle_deg": angle_deg, "direction": direction,
                           "duration_s": round(abs(angle_deg)/28.6, 2)})

    async def get_current_pose(self) -> dict | None:
        return {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}

    async def navigate_to_pose(self, x, y, yaw_deg=0.0, frame_id="map", timeout_s=60.0) -> str:
        self.calls.append("navigate_to_pose")
        return json.dumps({"status": "ok", "action": "navigate_to_pose",
                           "target": {"x": x, "y": y, "yaw_deg": yaw_deg}})


class MockMemory:
    def __init__(self):
        self.stored: list[dict] = []
        self.retrieved: list[str] = []
    def store(self, subtask, outcome, env_state, kind="task"):
        self.stored.append({"subtask": subtask, "outcome": outcome, "kind": kind})
    def retrieve(self, query, top_k=3, as_context_string=False, kind="task"):
        self.retrieved.append(query)
        return [] if not as_context_string else ""


# ---------------------------------------------------------------------------
# Imports do módulo a testar
# ---------------------------------------------------------------------------

from roboclaw.embodied.spot.location_memory import LocationMemory
from roboclaw.embodied.spot.location_tool import SpotLocationTool
from roboclaw.embodied.spot.tools import (
    SpotArmTool,
    SpotBaseTool,
    SpotPerceptionTool,
    create_spot_tools,
)

# ---------------------------------------------------------------------------
# Testes: SpotBaseTool
# ---------------------------------------------------------------------------

async def test_base_move_actions():
    svc = MockSpotService(); base = SpotBaseTool(svc)
    for action, expected in [
        ("move_forward",  "forward"),
        ("move_backward", "backward"),
        ("move_left",     "left"),
        ("move_right",    "right"),
    ]:
        r = await base.execute(action=action, distance_m=1.5)
        assert expected in r.lower(), f"'{expected}' não em: {r!r}"
    print("✓ spot_base: move_forward/backward/left/right")

async def test_base_rotate():
    svc = MockSpotService(); base = SpotBaseTool(svc)
    r = await base.execute(action="rotate_left",  angle_deg=90.0)
    assert "CCW" in r or "left" in r.lower()
    r = await base.execute(action="rotate_right", angle_deg=45.0)
    assert "CW" in r or "right" in r.lower()
    print("✓ spot_base: rotate_left / rotate_right")

async def test_base_navigate():
    svc = MockSpotService(); base = SpotBaseTool(svc)
    r = await base.execute(action="navigate_to_pose", x=3.0, y=1.5)
    assert "3.00" in r and "1.50" in r
    print("✓ spot_base: navigate_to_pose")

async def test_base_navigate_missing_xy():
    base = SpotBaseTool(MockSpotService())
    r = await base.execute(action="navigate_to_pose")
    assert "Erro" in r or "Error" in r
    print("✓ spot_base: navigate sem x/y → erro")

async def test_base_unknown_action():
    r = await SpotBaseTool(MockSpotService()).execute(action="teleport")
    assert "Erro" in r or "Error" in r
    print("✓ spot_base: ação inválida → erro")

async def test_base_schema():
    base = SpotBaseTool(MockSpotService())
    schema = base.to_schema()
    assert schema["type"] == "function"
    assert "action" in schema["function"]["parameters"]["properties"]
    print("✓ spot_base: JSON Schema válido")

# ---------------------------------------------------------------------------
# Testes: SpotArmTool — fases individuais
# ---------------------------------------------------------------------------

async def test_arm_segment_object():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="segment_object", object_name="cup")
    assert "1024" in r or "ponto" in r.lower()
    assert "segment_object" in svc.calls
    print("✓ spot_arm: segment_object")

async def test_arm_segment_no_name():
    r = await SpotArmTool(MockSpotService()).execute(action="segment_object")
    assert "Erro" in r or "Error" in r
    print("✓ spot_arm: segment_object sem object_name → erro")

async def test_arm_generate_grasps():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="generate_grasps")
    assert "5" in r or "pose" in r.lower()
    assert "generate_grasps" in svc.calls
    print("✓ spot_arm: generate_grasps")

async def test_arm_plan_trajectory():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="plan_trajectory")
    assert "cuRobo" in r or "trajetória" in r.lower() or "Trajetória" in r
    assert "plan_trajectory" in svc.calls
    print("✓ spot_arm: plan_trajectory")

async def test_arm_execute_grasp_close():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="execute_grasp", close_gripper=True)
    assert "closed" in r.lower() or "fechado" in r.lower()
    print("✓ spot_arm: execute_grasp (close)")

async def test_arm_execute_grasp_open():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="execute_grasp", close_gripper=False)
    assert "open" in r.lower() or "aberto" in r.lower()
    print("✓ spot_arm: execute_grasp (open)")

async def test_arm_execute_grasp_success_sets_pending_grasp_verification():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    await arm.execute(action="execute_grasp", close_gripper=True)
    assert svc.pending_grasp_verification is not None
    print("✓ spot_arm: execute_grasp bem-sucedido -> seta pending_grasp_verification")

async def test_arm_execute_grasp_failure_leaves_pending_grasp_verification_unset():
    svc = MockSpotService(fail_at="execute"); arm = SpotArmTool(svc)
    await arm.execute(action="execute_grasp", close_gripper=True)
    assert svc.pending_grasp_verification is None
    print("✓ spot_arm: execute_grasp falho -> não seta pending_grasp_verification")

async def test_arm_move_to_home():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="move_to_home")
    assert "home" in r.lower()
    assert "move_to_home" in svc.calls
    print("✓ spot_arm: move_to_home")

async def test_arm_open_gripper():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="open_gripper")
    assert "open" in r.lower() or "aberto" in r.lower()
    print("✓ spot_arm: open_gripper")

async def test_arm_close_gripper():
    svc = MockSpotService(); arm = SpotArmTool(svc)
    r = await arm.execute(action="close_gripper")
    assert "close" in r.lower() or "fechado" in r.lower()
    print("✓ spot_arm: close_gripper")

async def test_arm_unknown_action():
    r = await SpotArmTool(MockSpotService()).execute(action="fly")
    assert "Erro" in r or "Error" in r
    print("✓ spot_arm: ação inválida → erro")

# ---------------------------------------------------------------------------
# Testes: full_grasp_pipeline
# ---------------------------------------------------------------------------

async def test_full_pipeline_empty_close_fails():
    svc = MockSpotService(holding_object=False)
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="bottle")
    assert "fechou no vazio" in r and "não foi pego" in r
    assert svc.pending_grasp_verification is None
    print("✓ full_grasp_pipeline: gripper fechado no vazio (arm_f1x) -> falha")

async def test_full_pipeline_reports_gripper_evidence():
    svc = MockSpotService(holding_object=True)
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="bottle")
    assert "segurando algo" in r and "-0.45" in r
    # arm_f1x confirmou o grasp: nenhuma verificação visual pendente
    assert svc.pending_grasp_verification is None
    print("✓ full_grasp_pipeline: grasp confirmado por arm_f1x, sem verificação visual")

async def test_full_pipeline_without_gripper_reading_needs_visual_check():
    svc = MockSpotService(holding_object=None)
    arm = SpotArmTool(svc)
    await arm.execute(action="full_grasp_pipeline", object_name="bottle")
    assert svc.pending_grasp_verification == "bottle"
    print("✓ full_grasp_pipeline: sem leitura do gripper -> verificação visual pendente")

async def test_pick_and_place_success_order():
    svc = MockSpotService(holding_object=True); mem = MockMemory()
    arm = SpotArmTool(svc, episode_memory=mem)
    r = await arm.execute(action="pick_and_place", object_name="red cube", target_name="blue box")
    assert "Soltou 'red cube' sobre 'blue box'" in r, r
    assert svc.calls == [
        "open_gripper", "move_to_home",
        "segment_object", "generate_grasps", "capture_place_target",
        "segment_object", "generate_grasps", "plan_trajectory", "capture_held_object",
        "execute_grasp", "arm_move_cartesian", "plan_place", "execute_grasp",
        "arm_move_cartesian", "move_to_home", "segment_object", "check_stack",
    ]
    assert "Pilha confirmada pela altura" in r
    assert svc.pending_grasp_verification is None  # medida pela altura, sem verify_scene
    assert all(e["outcome"] == "success" for e in mem.stored)
    print("✓ pick_and_place: alvo percebido antes do pick, place planejado depois do lift")

async def test_pick_and_place_retries_target_graspgen():
    svc = MockSpotService(holding_object=True, grasps_fail_times=2)
    arm = SpotArmTool(svc)
    r = await arm.execute(action="pick_and_place", object_name="red cube", target_name="blue box")
    assert "Soltou 'red cube' sobre 'blue box'" in r, r
    assert svc.calls[:6] == [
        "open_gripper", "move_to_home", "segment_object",
        "generate_grasps", "generate_grasps", "generate_grasps",
    ]
    assert svc.calls[6] == "capture_place_target"
    print("✓ pick_and_place: GraspGen do alvo repetido até gerar pose")

async def test_pick_and_place_target_graspgen_gives_up_after_3():
    svc = MockSpotService(holding_object=True, grasps_fail_times=3)
    arm = SpotArmTool(svc)
    r = await arm.execute(action="pick_and_place", object_name="red cube", target_name="blue box")
    assert "GraspGen do alvo 'blue box' (3 tentativas)" in r, r
    assert svc.calls == ["open_gripper", "move_to_home", "segment_object"] + ["generate_grasps"] * 3
    print("✓ pick_and_place: GraspGen do alvo falha após 3 tentativas")

async def test_pick_and_place_empty_close_stops_before_lift():
    svc = MockSpotService(holding_object=False)
    arm = SpotArmTool(svc)
    r = await arm.execute(action="pick_and_place", object_name="red cube", target_name="blue box")
    assert "checagem do gripper" in r
    assert "plan_place" not in svc.calls and svc.calls[-1] == "execute_grasp"
    assert svc.pending_grasp_verification is None
    print("✓ pick_and_place: gripper vazio interrompe antes do lift/place")

async def test_pick_and_place_fallen_stack_fails():
    svc = MockSpotService(holding_object=True, fail_at="stack")
    r = await SpotArmTool(svc).execute(action="pick_and_place", object_name="red cube", target_name="blue box")
    assert "falhou em checagem da pilha" in r, r
    assert svc.failed_grasp == "red cube sobre blue box"
    print("✓ pick_and_place: objeto que não ficou sobre o alvo -> falha (S3 trial 114)")

async def test_pick_and_place_puts_object_back_when_place_plan_fails():
    svc = MockSpotService(holding_object=True, fail_at="plan_place")
    r = await SpotArmTool(svc).execute(action="pick_and_place", object_name="red cube", target_name="blue box")
    assert "devolvido à mesa" in r, r
    assert svc.calls[-3:] == ["plan_place", "arm_move_cartesian", "open_gripper"]
    print("✓ pick_and_place: place sem plano -> objeto devolvido à mesa, não fica no ar")

async def test_pick_and_place_requires_target():
    arm = SpotArmTool(MockSpotService())
    r = await arm.execute(action="pick_and_place", object_name="red cube")
    assert "requer object_name e target_name" in r
    print("✓ pick_and_place: sem target_name -> erro")

async def test_full_pipeline_success():
    svc = MockSpotService(); mem = MockMemory()
    arm = SpotArmTool(svc, episode_memory=mem)
    r = await arm.execute(action="full_grasp_pipeline", object_name="bottle")
    assert "bottle" in r
    assert "1." in r and "2." in r and "3." in r and "4." in r
    assert svc.calls == [
        "open_gripper", "move_to_home",
        "segment_object", "generate_grasps", "plan_trajectory", "execute_grasp",
    ]
    assert len(mem.stored) == 4
    assert all(e["outcome"] == "success" for e in mem.stored)
    assert svc.pending_grasp_verification == "bottle"
    print("✓ full_grasp_pipeline: sucesso completo (4 fases)")

async def test_full_pipeline_success_gated_by_stale_scene():
    svc = MockSpotService()
    svc.pending_scene_verification = "mesa"
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="bottle")
    assert "Erro" in r and "mesa" in r
    assert svc.calls == []  # bloqueado antes de tocar o hardware
    print("✓ full_grasp_pipeline: bloqueado por pending_scene_verification (lugar stale não confirmado)")

async def test_segment_object_gated_by_stale_scene():
    svc = MockSpotService()
    svc.pending_scene_verification = "mesa"
    arm = SpotArmTool(svc)
    r = await arm.execute(action="segment_object", object_name="cup")
    assert "Erro" in r and "mesa" in r
    assert svc.calls == []
    print("✓ segment_object: bloqueado por pending_scene_verification (lugar stale não confirmado)")

async def test_full_pipeline_fails_at_segment():
    svc = MockSpotService(fail_at="segment")
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "Fase 1" in r or "segmentação" in r.lower()
    assert "generate_grasps" not in svc.calls
    print("✓ full_grasp_pipeline: falha na fase 1 para pipeline corretamente")

async def test_full_pipeline_fails_at_grasps():
    svc = MockSpotService(fail_at="grasps")
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "Fase 2" in r or "GraspNet" in r or "grasp" in r.lower()
    assert "plan_trajectory" not in svc.calls
    print("✓ full_grasp_pipeline: falha na fase 2 para pipeline corretamente")

async def test_full_pipeline_fails_at_plan():
    svc = MockSpotService(fail_at="plan")
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "Fase 3" in r or "cuRobo" in r
    assert "execute_grasp" not in svc.calls
    print("✓ full_grasp_pipeline: falha na fase 3 para pipeline corretamente")

async def test_full_pipeline_fails_at_execute():
    svc = MockSpotService(fail_at="execute")
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "Fase 4" in r or "execução" in r.lower()
    print("✓ full_grasp_pipeline: falha na fase 4 para pipeline corretamente")

async def test_base_motion_refused_after_object_not_found():
    svc = MockSpotService(fail_at="segment")
    arm, base = SpotArmTool(svc), SpotBaseTool(svc)
    await arm.execute(action="full_grasp_pipeline", object_name="red cube")
    assert svc.object_not_found == "red cube"
    for kwargs in ({"action": "rotate_left", "angle_deg": 15}, {"action": "move_forward"},
                   {"action": "navigate_to_pose", "x": 1.0, "y": 0.0}):
        r = await base.execute(**kwargs)
        assert r.startswith("Erro") and "red cube" in r, r
    assert not {"rotate", "move_forward", "navigate_to_pose"} & set(svc.calls)
    print("✓ spot_base: recusado depois de o objeto não ser encontrado (sem busca às cegas)")

async def test_base_motion_allowed_again_after_object_found():
    svc = MockSpotService(holding_object=True)
    svc.object_not_found = "red cube"
    await SpotArmTool(svc).execute(action="segment_object", object_name="red cube")
    assert svc.object_not_found is None
    r = await SpotBaseTool(svc).execute(action="move_forward", distance_m=0.5)
    assert "forward" in r and "move_forward" in svc.calls
    print("✓ spot_base: liberado de novo quando a segmentação acha o objeto")

async def test_full_pipeline_execute_failure_sets_failed_grasp():
    svc = MockSpotService(fail_at="execute")
    await SpotArmTool(svc).execute(action="full_grasp_pipeline", object_name="blue cube")
    assert svc.failed_grasp == "blue cube"
    print("✓ full_grasp_pipeline: falha na fase 4 marca failed_grasp")

async def test_full_pipeline_empty_close_sets_failed_grasp_then_success_clears():
    svc = MockSpotService(holding_object=False)
    arm = SpotArmTool(svc)
    await arm.execute(action="full_grasp_pipeline", object_name="blue cube")
    assert svc.failed_grasp == "blue cube"
    svc._holding_object = True
    await arm.execute(action="full_grasp_pipeline", object_name="blue cube")
    assert svc.failed_grasp is None
    print("✓ full_grasp_pipeline: close vazio marca failed_grasp; grasp que segura limpa")

async def test_empty_close_stored_as_failed_episode():
    svc, mem = MockSpotService(holding_object=False), MockMemory()
    await SpotArmTool(svc, mem).execute(action="execute_grasp", close_gripper=True)
    assert mem.stored[-1] == {"subtask": "execute_grasp", "outcome": "failed", "kind": "task"}
    print("✓ execute_grasp: close sem objeto vai para a memória como falha, não sucesso")

async def test_memory_context_labelled_as_past():
    class _Mem(MockMemory):
        def retrieve(self, query, top_k=3, as_context_string=False, kind="task"):
            return "## Robotic episode memory (past experience)\n  1. [execute_grasp] holding"
    r = await SpotArmTool(MockSpotService(), _Mem()).execute(action="open_gripper")
    assert r.startswith("Gripper aberto.") and "ANTERIORES" in r
    assert r.index("ANTERIORES") < r.index("## Robotic episode memory")
    print("✓ memória episódica anexada com rótulo de execuções anteriores")

async def test_full_pipeline_no_name():
    r = await SpotArmTool(MockSpotService()).execute(action="full_grasp_pipeline")
    assert "Erro" in r or "Error" in r
    print("✓ full_grasp_pipeline: sem object_name → erro")

# ---------------------------------------------------------------------------
# Testes: full_grasp_pipeline + verificação OptiTrack
# ---------------------------------------------------------------------------

async def test_full_pipeline_optitrack_disabled_by_default():
    svc = MockSpotService()  # optitrack_ready=False por padrão
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "verify_grasp_optitrack" not in svc.calls
    assert "OptiTrack" not in r
    print("✓ full_grasp_pipeline: sem OptiTrack configurado, comportamento inalterado")

async def test_full_pipeline_optitrack_confirms_success():
    svc = MockSpotService(optitrack_ready=True)
    mem = MockMemory()
    arm = SpotArmTool(svc, episode_memory=mem)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "OptiTrack" in r
    assert svc.calls == [
        "open_gripper", "move_to_home",
        "segment_object", "generate_grasps", "plan_trajectory",
        "execute_grasp", "verify_grasp_optitrack",
    ]
    assert any(e["subtask"] == "verify_grasp_optitrack" for e in mem.stored)
    assert svc.pending_grasp_verification is None  # OptiTrack já é confirmação de hardware
    print("✓ full_grasp_pipeline: verificação OptiTrack roda quando configurada e confirma sucesso")

async def test_full_pipeline_optitrack_retries_after_failed_verification():
    svc = MockSpotService(optitrack_ready=True, optitrack_max_retries=2, optitrack_fail_times=1)
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "OptiTrack" in r
    # 1a tentativa falha na verificação -> reset (open_gripper+move_to_home) -> 2a tentativa confirma
    assert svc.calls.count("segment_object") == 2
    assert "open_gripper" in svc.calls and "move_to_home" in svc.calls
    print("✓ full_grasp_pipeline: falha na verificação OptiTrack reinicia o pipeline do zero")

async def test_full_pipeline_optitrack_exhausts_retries():
    svc = MockSpotService(optitrack_ready=True, optitrack_max_retries=1, fail_at="optitrack_verify")
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert "tentativas falharam" in r.lower()
    assert svc.calls.count("segment_object") == 2  # max_retries=1 => 2 tentativas totais
    print("✓ full_grasp_pipeline: esgota tentativas OptiTrack e reporta falha final")

async def test_full_pipeline_lift_recheck_catches_object_lost():
    # Cenário 5a trial 1 (2026-10-13): o close segurou, o cubo foi puxado no lift
    os.environ["ROBOCLAW_LIFT_AFTER_GRASP"] = "1"
    try:
        svc = MockSpotService(holding_object=True, holding_after_lift=[False])
        mem = MockMemory()
        arm = SpotArmTool(svc, episode_memory=mem)
        r = await arm.execute(action="full_grasp_pipeline", object_name="red cube")
    finally:
        del os.environ["ROBOCLAW_LIFT_AFTER_GRASP"]
    assert "não está mais na garra" in r and "fechou no vazio" in r
    assert svc.calls[-3:] == ["execute_grasp", "arm_move_cartesian", "gripper_state"]
    assert [e["outcome"] for e in mem.stored if e["subtask"] == "check_gripper"] == ["failed"]
    assert svc.failed_grasp == "red cube" and svc.holding_object is False
    print("✓ full_grasp_pipeline: releitura do gripper depois do lift pega o objeto perdido")

async def test_full_pipeline_lift_recheck_confirms_held_object():
    os.environ["ROBOCLAW_LIFT_AFTER_GRASP"] = "1"
    try:
        svc = MockSpotService(holding_object=True)
        arm = SpotArmTool(svc)
        r = await arm.execute(action="full_grasp_pipeline", object_name="red cube")
    finally:
        del os.environ["ROBOCLAW_LIFT_AFTER_GRASP"]
    assert "Garra conferida depois do lift" in r and "não foi pego" not in r
    print("✓ full_grasp_pipeline: objeto ainda na garra depois do lift -> sucesso")

async def test_full_pipeline_no_lift_no_recheck():
    # S3/S7 (sem lift no pipeline): a releitura logo após o close não diria nada novo
    svc = MockSpotService(holding_object=True)
    arm = SpotArmTool(svc)
    await arm.execute(action="full_grasp_pipeline", object_name="red cube")
    assert "gripper_state" not in svc.calls
    print("✓ full_grasp_pipeline: sem lift, sem releitura do gripper")

async def test_full_pipeline_optitrack_with_lost_object_retries():
    # OptiTrack confirmou o co-movimento mas a garra está vazia depois: reinicia o pipeline
    svc = MockSpotService(optitrack_ready=True, optitrack_max_retries=2, holding_object=True,
                          holding_after_lift=[False, True])
    arm = SpotArmTool(svc)
    r = await arm.execute(action="full_grasp_pipeline", object_name="cup")
    assert svc.calls.count("segment_object") == 2 and svc.calls.count("gripper_state") == 2
    assert "Garra conferida depois do lift" in r
    print("✓ full_grasp_pipeline: com OptiTrack, garra vazia depois do lift também reinicia")

# ---------------------------------------------------------------------------
# Testes: SpotPerceptionTool
# ---------------------------------------------------------------------------

async def test_perception_camera_status_ok():
    svc = MockSpotService()
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="camera_status")
    assert "prontas" in r.lower() or "ready" in r.lower()
    assert "RGB" in r and "Depth" in r and "CameraInfo" in r
    print("✓ spot_perception: camera_status — câmeras disponíveis")

async def test_perception_camera_status_missing():
    svc = MockSpotService()
    svc._latest_rgb = None   # simula câmera RGB ausente
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="camera_status")
    assert "NÃO" in r or "not" in r.lower() or "falta" in r.lower()
    assert "rgb" in r.lower()
    print("✓ spot_perception: camera_status — câmera ausente detectada")

async def test_perception_schema():
    schema = SpotPerceptionTool(MockSpotService()).to_schema()
    assert schema["type"] == "function"
    assert "camera_status" in schema["function"]["parameters"]["properties"]["action"]["enum"]
    print("✓ spot_perception: JSON Schema válido")

async def test_perception_unknown_action():
    r = await SpotPerceptionTool(MockSpotService()).execute(action="lidar_scan")
    assert "Erro" in r or "Error" in r
    print("✓ spot_perception: ação inválida → erro")

async def test_perception_verify_scene_returns_multimodal_result():
    svc = MockSpotService()
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="verify_scene")
    assert isinstance(r, list)
    assert r[0]["type"] == "text"
    assert r[1]["type"] == "image_url"
    assert r[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    print("✓ spot_perception: verify_scene — retorna imagem multimodal")

async def test_perception_verify_scene_accepts_and_flags_location():
    svc = MockSpotService()
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="verify_scene", location="hallway")
    assert isinstance(r, list)
    assert "ignorado" in r[0]["text"] and "check_scene" in r[0]["text"]
    assert any(part["type"] == "image_url" for part in r)
    print("✓ spot_perception: verify_scene com location -> aceita, avisa que foi ignorado")

async def test_perception_verify_scene_clears_pending_flags():
    svc = MockSpotService()
    svc.pending_scene_verification = "mesa"
    svc.pending_grasp_verification = "cup"
    perc = SpotPerceptionTool(svc)
    await perc.execute(action="verify_scene")
    assert svc.pending_scene_verification is None
    assert svc.pending_grasp_verification is None
    print("✓ spot_perception: verify_scene limpa pending_scene_verification e pending_grasp_verification")

async def test_perception_describe_scene_clears_pending_flags():
    svc = MockSpotService()
    svc.pending_scene_verification = "mesa"
    svc.pending_grasp_verification = "cup"
    perc = SpotPerceptionTool(svc)
    await perc.execute(action="describe_scene")
    assert svc.pending_scene_verification is None
    assert svc.pending_grasp_verification is None
    print("✓ spot_perception: describe_scene limpa pending_scene_verification e pending_grasp_verification")

async def test_perception_verify_scene_no_frame_available():
    svc = MockSpotService(fail_at="camera_capture")
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="verify_scene")
    assert isinstance(r, str)
    assert "Erro" in r or "error" in r.lower()
    print("✓ spot_perception: verify_scene — sem frame disponível → erro")

async def test_verify_scene_result_not_corrupted_by_memory_context():
    svc = MockSpotService()

    class _MemWithContext(MockMemory):
        def retrieve(self, query, top_k=3, as_context_string=False, kind="task"):
            self.retrieved.append(query)
            return "some relevant past experience" if as_context_string else []

    perc = SpotPerceptionTool(svc, episode_memory=_MemWithContext())
    r = await perc.execute(action="verify_scene")
    assert isinstance(r, list)  # not corrupted into a string by memory-context concatenation
    print("✓ spot_perception: verify_scene — resultado multimodal intacto mesmo com memória disponível")

async def test_perception_describe_scene_general_description():
    svc = MockSpotService()
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="describe_scene")
    assert isinstance(r, list)
    assert r[0]["type"] == "text"
    assert "describe" in r[0]["text"].lower()
    assert r[1]["type"] == "image_url"
    assert r[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    print("✓ spot_perception: describe_scene — descrição geral, sem question")

async def test_perception_describe_scene_with_question():
    svc = MockSpotService()
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="describe_scene", question="What color is the cup?")
    assert isinstance(r, list)
    assert "What color is the cup?" in r[0]["text"]
    print("✓ spot_perception: describe_scene — pergunta específica incluída no prompt")

async def test_perception_describe_scene_no_frame_available():
    svc = MockSpotService(fail_at="camera_capture")
    perc = SpotPerceptionTool(svc)
    r = await perc.execute(action="describe_scene")
    assert isinstance(r, str)
    assert "Erro" in r or "error" in r.lower()
    print("✓ spot_perception: describe_scene — sem frame disponível → erro")

# ---------------------------------------------------------------------------
# Testes: SpotLocationTool — go_to_location com nomes ambíguos
# ---------------------------------------------------------------------------

def _make_location_tool(svc, tmp_path):
    import pathlib as _pl
    lm = LocationMemory(_pl.Path(tmp_path) / "locs.json")
    return SpotLocationTool(svc, lm), lm

async def test_go_to_location_ambiguous_partial_match_refuses_and_lists_candidates():
    import tempfile as _tf
    svc = MockSpotService()
    with _tf.TemporaryDirectory() as tmp:
        loc, lm = _make_location_tool(svc, tmp)
        lm.save("Table A", x=1.0, y=0.0)
        lm.save("Table B", x=2.0, y=0.0)
        lm.save("Table C", x=3.0, y=0.0)
        r = await loc.execute(action="go_to_location", name="table")
        assert "Table A" in r and "Table B" in r and "Table C" in r
        assert "mais de um lugar" in r
    print("✓ spot_location: go_to_location('table') com Table A/B/C salvos → recusa e lista candidatos")

async def test_go_to_location_unambiguous_partial_match_still_navigates():
    import tempfile as _tf
    svc = MockSpotService()
    with _tf.TemporaryDirectory() as tmp:
        loc, lm = _make_location_tool(svc, tmp)
        lm.save("kitchen table", x=1.0, y=0.0)
        r = await loc.execute(action="go_to_location", name="table")
        assert "Cheguei" in r
    print("✓ spot_location: go_to_location('table') com um único lugar parecido → navega normalmente")

async def test_location_memory_find_matches():
    import pathlib as _pl, tempfile as _tf
    with _tf.TemporaryDirectory() as tmp:
        lm = LocationMemory(_pl.Path(tmp) / "locs.json")
        lm.save("Table A", x=1.0, y=0.0)
        lm.save("Table B", x=2.0, y=0.0)
        assert len(lm.find_matches("table")) == 2
        assert lm.get("table") is None
        assert lm.get("Table A")["x"] == 1.0
    print("✓ LocationMemory: find_matches expõe candidatos; get() não escolhe um sozinho quando ambíguo")

# ---------------------------------------------------------------------------
# Testes: integração memória + factory
# ---------------------------------------------------------------------------

async def test_memory_hooks_all_groups():
    svc = MockSpotService(); mem = MockMemory()
    import pathlib as _pl
    import tempfile as _tf

    from roboclaw.embodied.spot.location_memory import LocationMemory as _LM
    with _tf.TemporaryDirectory() as _tmp:
        _lm = _LM(_pl.Path(_tmp) / "locs.json")
        tools = create_spot_tools(svc, mem, location_memory=_lm)
        base = next(t for t in tools if t.name == "spot_base")
        arm  = next(t for t in tools if t.name == "spot_arm")
        perc = next(t for t in tools if t.name == "spot_perception")

        await base.execute(action="move_forward", distance_m=1.0)
        await arm.execute(action="segment_object", object_name="cup")
        await perc.execute(action="camera_status")

        assert len(mem.stored) >= 3
    subtasks = [e["subtask"] for e in mem.stored]
    assert "move_forward" in subtasks
    assert "segment_object" in subtasks
    assert "camera_status" in subtasks
    assert len(mem.retrieved) >= 3
    print("✓ integração: store() e retrieve() disparados em todos os grupos")

async def test_factory_names():
    tools = create_spot_tools(MockSpotService())
    names = {t.name for t in tools}
    assert {"spot_base", "spot_arm", "spot_perception"}.issubset(names)
    assert len(tools) >= 3  # pode incluir spot_location
    print("✓ factory: 3 tools com nomes corretos")

async def test_all_schemas_valid():
    for tool in create_spot_tools(MockSpotService()):
        schema = tool.to_schema()
        assert schema["type"] == "function"
        fn = schema["function"]
        assert "name" in fn and "description" in fn and "parameters" in fn
        assert fn["parameters"]["required"] == ["action"]
    print("✓ todos os tools: JSON Schema válido para o ToolRegistry")

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def main():
    print("=" * 62)
    print("Spot Tools (grasp_pipeline) — testes isolados")
    print("=" * 62); print()

    tests = [
        # Base
        test_base_move_actions,
        test_base_rotate,
        test_base_navigate,
        test_base_navigate_missing_xy,
        test_base_unknown_action,
        test_base_schema,
        # Arm — fases individuais
        test_arm_segment_object,
        test_arm_segment_no_name,
        test_arm_generate_grasps,
        test_arm_plan_trajectory,
        test_arm_execute_grasp_close,
        test_arm_execute_grasp_open,
        test_arm_execute_grasp_success_sets_pending_grasp_verification,
        test_arm_execute_grasp_failure_leaves_pending_grasp_verification_unset,
        test_arm_move_to_home,
        test_arm_open_gripper,
        test_arm_close_gripper,
        test_arm_unknown_action,
        # Full pipeline
        test_full_pipeline_success,
        test_full_pipeline_success_gated_by_stale_scene,
        test_segment_object_gated_by_stale_scene,
        test_full_pipeline_fails_at_segment,
        test_full_pipeline_fails_at_grasps,
        test_full_pipeline_fails_at_plan,
        test_full_pipeline_fails_at_execute,
        test_full_pipeline_no_name,
        test_base_motion_refused_after_object_not_found,
        test_base_motion_allowed_again_after_object_found,
        test_full_pipeline_execute_failure_sets_failed_grasp,
        test_full_pipeline_empty_close_sets_failed_grasp_then_success_clears,
        test_empty_close_stored_as_failed_episode,
        test_memory_context_labelled_as_past,
        test_full_pipeline_optitrack_disabled_by_default,
        test_full_pipeline_optitrack_confirms_success,
        test_full_pipeline_optitrack_retries_after_failed_verification,
        test_full_pipeline_optitrack_exhausts_retries,
        test_full_pipeline_empty_close_fails,
        test_full_pipeline_reports_gripper_evidence,
        test_full_pipeline_lift_recheck_catches_object_lost,
        test_full_pipeline_lift_recheck_confirms_held_object,
        test_full_pipeline_no_lift_no_recheck,
        test_full_pipeline_optitrack_with_lost_object_retries,
        test_full_pipeline_without_gripper_reading_needs_visual_check,
        test_pick_and_place_success_order,
        test_pick_and_place_retries_target_graspgen,
        test_pick_and_place_target_graspgen_gives_up_after_3,
        test_pick_and_place_empty_close_stops_before_lift,
        test_pick_and_place_requires_target,
        test_pick_and_place_fallen_stack_fails,
        test_pick_and_place_puts_object_back_when_place_plan_fails,
        # Percepção
        test_perception_camera_status_ok,
        test_perception_camera_status_missing,
        test_perception_schema,
        test_perception_unknown_action,
        test_perception_verify_scene_returns_multimodal_result,
        test_perception_verify_scene_accepts_and_flags_location,
        test_perception_verify_scene_clears_pending_flags,
        test_perception_describe_scene_clears_pending_flags,
        test_perception_verify_scene_no_frame_available,
        test_verify_scene_result_not_corrupted_by_memory_context,
        test_perception_describe_scene_general_description,
        test_perception_describe_scene_with_question,
        test_perception_describe_scene_no_frame_available,
        # SpotLocationTool — ambiguidade
        test_go_to_location_ambiguous_partial_match_refuses_and_lists_candidates,
        test_go_to_location_unambiguous_partial_match_still_navigates,
        test_location_memory_find_matches,
        # Integração
        test_memory_hooks_all_groups,
        test_factory_names,
        test_all_schemas_valid,
    ]

    failed = 0
    for t in tests:
        try:
            await t()
        except Exception:
            import traceback
            print(f"✗ {t.__name__}: FAILED")
            traceback.print_exc()
            failed += 1

    print()
    print("=" * 62)
    total = len(tests)
    if failed:
        print(f"{failed}/{total} FALHARAM.")
    else:
        print(f"Todos os {total} testes passaram.")
    print("=" * 62)
    return failed

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
