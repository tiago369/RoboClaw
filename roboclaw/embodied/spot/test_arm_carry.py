"""
test_arm_carry.py — braço em navegação + manipulação, sem ROS2/hardware:
move_to_home não solta um objeto segurado, e a base só anda com o braço
recolhido ou em carry, pela pose lida (ArmPoseController.carry_for_base_motion
via Navigator.motion_block).
cd RoboClaw && python roboclaw/embodied/spot/test_arm_carry.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from roboclaw.embodied.spot.arm_pose_control import ArmPoseController  # noqa: E402
from roboclaw.embodied.spot.navigation import Navigator  # noqa: E402


# Mensagens ROS falsas: só o que _send_pose monta (o venv não tem ROS2).
def _msg(**fields):
    return type("Msg", (), {"__init__": lambda self: self.__dict__.update(
        {k: (v() if callable(v) else v) for k, v in fields.items()})})


_Point = _msg(x=0.0, y=0.0, z=0.0)
_Quat = _msg(x=0.0, y=0.0, z=0.0, w=1.0)
_Pose = _msg(position=_Point, orientation=_Quat)
_Header = _msg(frame_id="")
for _name, _attrs in {
    "control_msgs.msg": {"GripperCommand": _msg(position=0.0, max_effort=0.0)},
    "geometry_msgs.msg": {"PoseStamped": _msg(header=_Header, pose=_Pose)},
    "grasp_pipeline_interfaces.srv": {
        "Grasping": SimpleNamespace(Request=_msg(arm_command=None, gripper_command=None))},
}.items():
    sys.modules[_name] = SimpleNamespace(**_attrs)


class _Gripper:
    def __init__(self, holding: bool | None):
        self.holding = holding

    def holding_check(self) -> dict:
        return {"holding_object": self.holding}


class _GraspingClient:
    def __init__(self, svc, carry_ok: bool):
        self._svc, self._carry_ok = svc, carry_ok
        self.home_stuck = False  # home falha até reset_arm_posture (punho preso)

    def wait_for_service(self, timeout_sec: float) -> bool:
        return True

    def call_async(self, req):
        p = req.arm_command.pose.position
        carry = p.x == 0.57
        self._svc.sent.append(("carry" if carry else "pose", req.gripper_command.position))
        home = p.x == 0.703
        ok = (self._carry_ok or not carry) and not (home and self.home_stuck)
        if ok:  # the hand ends where it was sent
            self._svc.hand = (p.x, p.y, p.z)
        return SimpleNamespace(success=ok)


_STOW = (0.554, 0.0, 0.261)


def _controller(holding: bool | None = None, carry_ok: bool = True,
                hand: tuple | None = _STOW) -> ArmPoseController:
    """ArmPoseController real sobre um SpotService falso: grasping_service
    registra os comandos em svc.sent (a pose de carry é a de x=0.57) e leva a
    "mão" (svc.hand, lida por get_pose no lugar do TF) para onde foi mandada.
    hand=None simula o TF body->hand indisponível."""
    svc = SimpleNamespace(_gripper_state=_Gripper(holding), _last_gripper_position=1.0, sent=[], hand=hand)
    svc._ensure_ready = svc._ensure_grasp_clients = lambda: None
    svc._grasping_client = _GraspingClient(svc, carry_ok)

    async def await_future(future, timeout_s):
        return future
    svc._await_future = await_future

    async def reset_arm_posture(holding):
        svc.sent.append(("reset_carry" if holding else "reset_stow", None))
        svc._grasping_client.home_stuck = False
        return json.dumps({"status": "ok"})
    svc.reset_arm_posture = reset_arm_posture
    arm = ArmPoseController(svc)
    arm.sent = svc.sent

    async def get_pose():
        if svc.hand is None:
            return None
        return dict(zip(("x", "y", "z"), svc.hand))
    arm.get_pose = get_pose
    return arm


class _Monitor:
    def __init__(self, verdict: str = "ok"):
        self.verdict = verdict

    async def status(self) -> dict:
        return {"verdict": self.verdict, "reason": "aderência 20%", "adherence_pct": 20.0}


async def test_home_opens_gripper_when_empty():
    arm = _controller(holding=False)
    await arm.move_to_home()
    assert arm.sent == [("pose", 1.0)]
    print("✓ move_to_home: gripper vazio -> abre")


async def test_home_keeps_held_object():
    arm = _controller(holding=True)
    await arm.move_to_home()
    assert arm.sent == [("pose", 0.0)]
    print("✓ move_to_home: segurando algo -> mantém o gripper fechado")


async def test_home_stuck_after_carry_resets_posture_and_retries():
    # S3 2026-10-02: from the carry pose the hand reached home with the wrist at ~70 deg
    for holding, reset in ((False, "reset_stow"), (True, "reset_carry")):
        arm = _controller(holding=holding)
        arm._svc._grasping_client.home_stuck = True
        result = json.loads(await arm.move_to_home())
        assert result["status"] == "ok"
        assert [a for a, _ in arm.sent] == ["pose", reset, "pose"]
    print("✓ move_to_home preso: postura fixa do driver (stow, ou carry se segurando) e home de novo")


async def test_stowed_arm_needs_no_carry():
    arm = _controller()
    assert await arm.carry_for_base_motion() is None
    assert arm.sent == []
    print("✓ base anda sem mexer no braço recolhido")


async def test_extended_arm_goes_to_carry_once():
    arm = _controller(holding=True)
    await arm.move_to_home()
    assert await arm.carry_for_base_motion() is None
    assert await arm.carry_for_base_motion() is None
    assert [a for a, _ in arm.sent] == ["pose", "carry"]
    print("✓ braço estendido vai para carry antes de a base andar (uma vez)")


async def test_arm_left_at_home_before_a_restart_goes_to_carry():
    # the bridge restarts with the hand already at home (end of an S3 trial): no
    # command was sent in this process, the pose read says it is extended
    arm = _controller(hand=(0.703, 0.0, 0.497))
    assert await arm.carry_for_base_motion() is None
    assert [a for a, _ in arm.sent] == ["carry"]
    print("✓ braço deixado na home antes de um restart do bridge -> carry antes de andar")


async def test_unknown_arm_pose_blocks_base_motion():
    arm = _controller(hand=None)
    blocked = json.loads(await arm.carry_for_base_motion())
    assert blocked["status"] == "error" and "desconhecida" in blocked["error"]
    assert arm.sent == []
    print("✓ pose do braço desconhecida (sem TF) -> movimento da base recusado")


async def test_failed_carry_blocks_base_motion():
    arm = _controller(carry_ok=False)
    await arm.move_to_home()
    blocked = json.loads(await arm.carry_for_base_motion())
    assert blocked["status"] == "error" and "carry" in blocked["error"]
    print("✓ carry falhou -> movimento da base recusado")


async def test_motion_block_checks_localization_before_moving_arm():
    arm = _controller()
    await arm.move_to_home()
    nav = Navigator(SimpleNamespace(_arm_pose=arm), _Monitor("degraded"))
    blocked = json.loads(await nav.motion_block())
    assert blocked["failure_category"] == "localization"
    assert [a for a, _ in arm.sent] == ["pose"]
    nav = Navigator(SimpleNamespace(_arm_pose=arm), _Monitor("ok"))
    assert await nav.motion_block() is None
    assert [a for a, _ in arm.sent] == ["pose", "carry"]
    print("✓ motion_block: localização degradada recusa sem mexer no braço; ok -> carry")


async def main() -> int:
    tests = [
        test_home_opens_gripper_when_empty,
        test_home_keeps_held_object,
        test_home_stuck_after_carry_resets_posture_and_retries,
        test_stowed_arm_needs_no_carry,
        test_extended_arm_goes_to_carry_once,
        test_arm_left_at_home_before_a_restart_goes_to_carry,
        test_unknown_arm_pose_blocks_base_motion,
        test_failed_carry_blocks_base_motion,
        test_motion_block_checks_localization_before_moving_arm,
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
    print(f"{failed}/{len(tests)} FALHARAM." if failed else f"Todos os {len(tests)} testes passaram.")
    return failed


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
