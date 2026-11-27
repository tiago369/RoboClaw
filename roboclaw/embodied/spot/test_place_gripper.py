"""
test_place_gripper.py — GripperStateMonitor (leitura de arm_f1x) e a altura
do place de PlacePlanner, sem ROS2 (geometry_msgs stubado).
cd RoboClaw && python -m pytest roboclaw/embodied/spot/test_place_gripper.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from types import SimpleNamespace

from roboclaw.embodied.spot.gripper_state import GripperStateMonitor
from roboclaw.embodied.spot.place_planner import _CU_ROBO_DEPTH_OFFSET_M, PlacePlanner


def _joint_states(position: float):
    return SimpleNamespace(name=["arm_sh0", "arm_f1x"], position=[0.3, position])


def test_gripper_unknown_before_joint_states():
    assert GripperStateMonitor().holding_check() == {
        "gripper_position_rad": None, "holding_object": None, "gripper_state": None}


def test_gripper_closed_on_nothing():
    m = GripperStateMonitor()
    m._joint_states_cb(_joint_states(-0.01))
    assert m.holding_check()["holding_object"] is False


def test_gripper_stopped_on_object():
    m = GripperStateMonitor()
    m._joint_states_cb(_joint_states(-0.45))
    assert m.holding_check() == {
        "gripper_position_rad": -0.45, "holding_object": True, "gripper_state": "holding"}


def test_gripper_stalled_almost_open_is_not_holding():
    m = GripperStateMonitor()
    m._joint_states_cb(_joint_states(-1.45))
    assert m.holding_check()["holding_object"] is False
    assert m.holding_check()["gripper_state"] == "stalled_open"


def test_gripper_ignores_messages_without_f1x():
    m = GripperStateMonitor()
    m._joint_states_cb(_joint_states(-0.45))
    m._joint_states_cb(SimpleNamespace(name=["arm_sh0"], position=[0.1]))
    assert m.holding_check()["gripper_position_rad"] == -0.45


class _Pose:
    def __init__(self):
        self.position = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.orientation = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)


class _Trajectory:
    def __init__(self, target_extent, held_extent):
        self._extents = [target_extent, held_extent]
        self.planned = None

    def body_candidates(self):
        c = _Pose()
        c.position.x, c.position.y, c.position.z = 0.7, 0.1, -0.05
        return "tf", [c]

    def cloud_z_extent_body(self, transform):
        return self._extents.pop(0)

    async def request_plan(self, poses, timeout_s):
        self.planned = poses
        p = poses[0].position
        return json.dumps({"status": "ok", "action": "plan_trajectory", "note": "x",
                           "target_pose": {"position": {"x": p.x, "y": p.y, "z": p.z}}})


def _plan(target_extent, held_extent, grasp_hand_z, clearance_m):
    sys.modules.setdefault("geometry_msgs", types.ModuleType("geometry_msgs"))
    msg = types.ModuleType("geometry_msgs.msg"); msg.Pose = _Pose
    sys.modules["geometry_msgs.msg"] = msg
    traj = _Trajectory(target_extent, held_extent)
    planner = PlacePlanner(SimpleNamespace(_grasp_trajectory=traj))
    assert json.loads(planner.capture_target("blue box"))["status"] == "ok"
    assert json.loads(planner.capture_held())["status"] == "ok"
    result = json.loads(asyncio.run(planner.plan(grasp_hand_z, clearance_m, 90.0)))
    return result, traj.planned


def test_place_height_lifts_hand_by_target_top_minus_held_bottom():
    # alvo: mesa em -0.30, topo em -0.20; objeto: base em -0.30; hand pegou em -0.10
    result, poses = _plan((-0.30, -0.20), (-0.30, -0.25), grasp_hand_z=-0.10, clearance_m=0.03)
    assert result["action"] == "plan_place" and "note" not in result
    assert abs(poses[0].position.z - (-0.10 + 0.10 + 0.03 + _CU_ROBO_DEPTH_OFFSET_M)) < 1e-9
    assert (poses[0].position.x, poses[0].position.y) == (0.7, 0.1)


def test_place_height_uses_lowest_base_as_common_surface():
    # base do objeto vista alta demais (só o topo visível): usa a base do alvo
    _, poses = _plan((-0.30, -0.20), (-0.26, -0.25), grasp_hand_z=-0.10, clearance_m=0.0)
    assert abs(poses[0].position.z - (-0.10 + 0.10 + _CU_ROBO_DEPTH_OFFSET_M)) < 1e-9


def test_plan_place_requires_captures():
    planner = PlacePlanner(SimpleNamespace())
    result = json.loads(asyncio.run(planner.plan(0.0, 0.03, 90.0)))
    assert result["status"] == "error"


def _stack_planner(placed_top_z: float, target_top_z: float = -0.20) -> PlacePlanner:
    sys.modules.setdefault("rclpy", types.ModuleType("rclpy"))
    sys.modules.setdefault("rclpy.time", types.SimpleNamespace(Time=lambda: None))
    svc = SimpleNamespace(
        _last_segmented_points=SimpleNamespace(header=SimpleNamespace(frame_id="hand_color_image_sensor")),
        _tf_buffer=SimpleNamespace(lookup_transform=lambda target, source, stamp: "tf"),
        _grasp_trajectory=SimpleNamespace(cloud_z_extent_body=lambda tf: (placed_top_z - 0.05, placed_top_z)),
    )
    planner = PlacePlanner(svc)
    planner._target_name, planner._target_extent = "blue cube", (target_top_z - 0.06, target_top_z)
    return planner


def test_check_stack_object_on_top_of_target():
    result = json.loads(_stack_planner(placed_top_z=-0.145).check_stack("red cube"))
    assert result["status"] == "ok" and abs(result["rise_m"] - 0.055) < 1e-9


def test_check_stack_object_fallen_beside_target():
    # S3 trial 114: the tower fell -- the placed cube's top is level with the target's
    result = json.loads(_stack_planner(placed_top_z=-0.198).check_stack("red cube"))
    assert result["status"] == "error" and "não ficou sobre 'blue cube'" in result["error"]
