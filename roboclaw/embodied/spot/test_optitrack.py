"""
test_optitrack.py — testes isolados sem ROS2 real, sem hardware.
cd RoboClaw && python roboclaw/embodied/spot/test_optitrack.py

Cobre dois níveis:
  1. GraspCoMotionVerifier.check() / OptiTrackConfig — matemática pura.
  2. SpotService.verify_grasp_optitrack() — o método real (não um stub),
     rodando contra um /tf falso via MockTfBuffer, que simula uma ponte
     OptiTrack publicando os frames do gripper e do objeto.

rclpy/tf2_ros são stubados em sys.modules (como test_tools.py faz para o
agent) porque não há ROS2 instalado neste ambiente de teste — o método real
importa esses módulos preguiçosamente dentro do corpo da função, então só
precisamos fingir que eles existem, não reimplementar o rclpy inteiro.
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

# ---------------------------------------------------------------------------
# Stub da cadeia roboclaw.agent — só para permitir `import roboclaw.embodied
# .spot.*`, já que embodied/spot/__init__.py importa .tools, que importa
# roboclaw.agent.tools.base (mesmo truque de test_tools.py).
# ---------------------------------------------------------------------------
for _n in ("roboclaw.agent", "roboclaw.agent.tools", "roboclaw.agent.tools.base"):
    _s = types.ModuleType(_n); _s.__path__ = []; sys.modules[_n] = _s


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
# Stub de rclpy/tf2_ros — verify_grasp_optitrack() e
# lookup_relative_translation() importam esses módulos preguiçosamente
# (dentro do corpo da função), então só precisam existir em sys.modules com
# a superfície mínima usada pelo código real.
# ---------------------------------------------------------------------------

class LookupException(Exception): pass
class ConnectivityException(Exception): pass
class ExtrapolationException(Exception): pass


class _FakeTime:
    def __init__(self, *a, **kw): pass


class _FakeDuration:
    def __init__(self, seconds: float = 0.0): self.seconds = seconds


_rclpy = types.ModuleType("rclpy"); _rclpy.__path__ = []
_rclpy_time = types.ModuleType("rclpy.time"); _rclpy_time.Time = _FakeTime
_rclpy_duration = types.ModuleType("rclpy.duration"); _rclpy_duration.Duration = _FakeDuration
_tf2_ros = types.ModuleType("tf2_ros")
_tf2_ros.LookupException = LookupException
_tf2_ros.ConnectivityException = ConnectivityException
_tf2_ros.ExtrapolationException = ExtrapolationException

sys.modules["rclpy"] = _rclpy
sys.modules["rclpy.time"] = _rclpy_time
sys.modules["rclpy.duration"] = _rclpy_duration
sys.modules["tf2_ros"] = _tf2_ros

# ---------------------------------------------------------------------------
# Imports do módulo a testar (depois dos stubs acima)
# ---------------------------------------------------------------------------

from roboclaw.embodied.spot.optitrack import GraspCoMotionVerifier, OptiTrackConfig
from roboclaw.embodied.spot.service import SpotService

# ---------------------------------------------------------------------------
# Mock do /tf — simula uma ponte OptiTrack publicando gripper/objeto
# ---------------------------------------------------------------------------

class _V3:
    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = x, y, z


class _Transform:
    def __init__(self, x: float, y: float, z: float):
        self.translation = _V3(x, y, z)


class _TransformStamped:
    def __init__(self, x: float, y: float, z: float):
        self.transform = _Transform(x, y, z)


class MockTfBuffer:
    """
    Simula um tf2_ros.Buffer alimentado por uma ponte OptiTrack real.

    `sequence`: lista de (x, y, z) — cada chamada a lookup_transform() consome
    o próximo item. Quando a lista esgota, levanta `LookupException` (marcador
    ocluso / ponte fora do ar), a menos que `raise_exc` seja passado para
    forçar uma exceção específica desde já.
    """

    def __init__(self, sequence: list[tuple[float, float, float]] | None = None,
                 raise_exc: type[Exception] | None = None):
        self._sequence = list(sequence or [])
        self._raise_exc = raise_exc
        self.calls = 0

    def lookup_transform(self, target_frame, source_frame, time, timeout=None):
        self.calls += 1
        if self._raise_exc:
            raise self._raise_exc("mock: transform indisponível")
        if not self._sequence:
            raise LookupException("mock: sequência de transforms esgotada")
        x, y, z = self._sequence.pop(0)
        return _TransformStamped(x, y, z)


def _make_service(sequence=None, raise_exc=None, tolerance_m: float = 0.03) -> tuple[SpotService, MockTfBuffer]:
    """SpotService com ROS2 'inicializado' via bypass e um /tf falso injetado."""
    cfg = OptiTrackConfig(
        enabled=True, gripper_frame="gripper", object_frame="object",
        position_tolerance_m=tolerance_m, settle_time_s=0.0,
    )
    svc = SpotService(optitrack_config=cfg)
    svc._ready = True  # pula _init_ros() (rclpy.create_node real)
    tf_buffer = MockTfBuffer(sequence=sequence, raise_exc=raise_exc)
    svc._tf_buffer = tf_buffer
    svc._optitrack_verifier = GraspCoMotionVerifier(tf_buffer, cfg)
    return svc, tf_buffer


# O lift da verificação é ArmPoseController.move_cartesian(dz=...) (vertical; era o carry até 2026-10-13).
async def _ok_carry(dz: float = 0.0, timeout_s: float = 15.0) -> str:
    return json.dumps({"status": "ok", "action": "arm_move_cartesian"})


async def _failing_carry(dz: float = 0.0, timeout_s: float = 15.0) -> str:
    return json.dumps({
        "status": "error", "action": "arm_move_cartesian",
        "failure_category": "planning", "error": "Falha ao executar arm_move_cartesian",
    })


# ---------------------------------------------------------------------------
# Testes: OptiTrackConfig / GraspCoMotionVerifier.check() — matemática pura
# ---------------------------------------------------------------------------

def test_config_not_ready_when_frames_blank():
    assert not OptiTrackConfig().ready
    assert not OptiTrackConfig(enabled=True).ready
    assert not OptiTrackConfig(enabled=True, gripper_frame="gripper").ready
    print("✓ OptiTrackConfig: not ready com frames em branco")


def test_config_ready_when_enabled_and_frames_set():
    cfg = OptiTrackConfig(enabled=True, gripper_frame="gripper", object_frame="object")
    assert cfg.ready
    print("✓ OptiTrackConfig: ready quando enabled + frames configurados")


def test_check_reports_co_motion_when_transform_unchanged():
    v = GraspCoMotionVerifier(None, OptiTrackConfig(enabled=True, gripper_frame="g", object_frame="o"))
    co_motion, drift = v.check((0.1, 0.0, 0.05), (0.1, 0.0, 0.05))
    assert co_motion and drift == 0.0
    print("✓ check(): co-movimento perfeito -> drift 0.0")


def test_check_reports_no_co_motion_when_object_stayed_behind():
    v = GraspCoMotionVerifier(None, OptiTrackConfig(enabled=True, gripper_frame="g", object_frame="o",
                                                     position_tolerance_m=0.03))
    co_motion, drift = v.check((0.1, 0.0, 0.05), (0.1, 0.0, 0.25))
    assert not co_motion and drift > 0.03
    print("✓ check(): objeto ficou para trás -> sem co-movimento")


# ---------------------------------------------------------------------------
# Testes: SpotService.verify_grasp_optitrack() — método real, /tf mockado
# ---------------------------------------------------------------------------

async def test_verify_optitrack_ready_property():
    svc_off, _ = _make_service()
    svc_off._optitrack_cfg.enabled = False
    assert svc_off.optitrack_ready is False

    svc_on, _ = _make_service(sequence=[(0, 0, 0)])
    assert svc_on.optitrack_ready is True
    print("✓ SpotService.optitrack_ready reflete a config")


async def test_verify_confirms_success_on_stable_relative_transform():
    svc, tf = _make_service(sequence=[(0.10, 0.0, 0.05), (0.11, 0.0, 0.06)])
    svc._arm_pose = types.SimpleNamespace(move_cartesian=_ok_carry)
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    assert data["status"] == "ok", result
    assert data["co_motion"] is True
    assert tf.calls == 2
    print("✓ verify_grasp_optitrack: co-movimento estável -> sucesso")


async def test_verify_fails_when_object_did_not_follow_gripper():
    # objeto ficou parado enquanto o braço fez o carry -> translação relativa
    # muda por ~quanto o gripper se moveu
    svc, tf = _make_service(sequence=[(0.10, 0.0, 0.05), (0.10, 0.0, 0.35)])
    svc._arm_pose = types.SimpleNamespace(move_cartesian=_ok_carry)
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    assert data["status"] == "error", result
    assert data["failure_category"] == "grasp"
    assert data["drift_m"] > data["tolerance_m"]
    print("✓ verify_grasp_optitrack: objeto não seguiu o gripper -> failure_category=grasp")


async def test_verify_fails_when_transform_unavailable_before_lift():
    svc, tf = _make_service(raise_exc=LookupException)
    svc._arm_pose = types.SimpleNamespace(move_cartesian=_ok_carry)
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    assert data["status"] == "error", result
    assert data["failure_category"] == "image_capture"
    assert "antes do lift" in data["error"]
    print("✓ verify_grasp_optitrack: transform indisponível antes do lift -> image_capture")


async def test_verify_fails_when_transform_lost_after_lift():
    # só uma leitura disponível (antes do lift); a segunda (depois) esgota a
    # sequência -> LookupException simula o marcador ficando ocluso durante o carry
    svc, tf = _make_service(sequence=[(0.10, 0.0, 0.05)])
    svc._arm_pose = types.SimpleNamespace(move_cartesian=_ok_carry)
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    assert data["status"] == "error", result
    assert data["failure_category"] == "image_capture"
    assert "perdido após o lift" in data["error"]
    print("✓ verify_grasp_optitrack: transform perdido após o lift -> image_capture")


async def test_verify_propagates_carry_move_failure_as_is():
    svc, tf = _make_service(sequence=[(0.10, 0.0, 0.05)])
    svc._arm_pose = types.SimpleNamespace(move_cartesian=_failing_carry)
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    assert data["status"] == "error", result
    assert data["failure_category"] == "planning"
    assert data["action"] == "arm_move_cartesian"
    # só a leitura "antes" deve ter acontecido — o carry falhou antes da segunda
    assert tf.calls == 1
    print("✓ verify_grasp_optitrack: falha no carry propagada sem checar drift")


async def test_verify_returns_structured_error_when_not_configured():
    """verify_grasp_optitrack() é chamado por spot_arm só quando optitrack_ready
    é True, mas não deve estourar um AttributeError cru se for chamado mesmo
    assim — deve devolver o mesmo tipo de erro estruturado que todo outro
    método deste arquivo usa para pré-condições não satisfeitas."""
    svc = SpotService()  # sem optitrack_config -> _optitrack_verifier é None
    svc._ready = True
    result = await svc.verify_grasp_optitrack()
    data = json.loads(result)
    assert data["status"] == "error", result
    assert data["failure_category"] == "image_capture"
    print("✓ verify_grasp_optitrack: chamado sem OptiTrack configurado -> erro estruturado, não crash")


async def test_verify_never_moves_arm_when_before_lookup_fails():
    """Não faz sentido arriscar um lift se já não sabemos onde o objeto está."""
    svc, tf = _make_service(raise_exc=ConnectivityException)
    calls: list[str] = []

    async def _tracking_carry(dz: float = 0.0, timeout_s: float = 15.0) -> str:
        calls.append("move_arm_to_carry")
        return await _ok_carry(dz, timeout_s)

    svc._arm_pose = types.SimpleNamespace(move_cartesian=_tracking_carry)
    await svc.verify_grasp_optitrack()
    assert calls == []
    print("✓ verify_grasp_optitrack: não move o braço se a leitura inicial já falhou")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def main():
    print("=" * 62)
    print("OptiTrack — testes isolados (config, check(), verify_grasp_optitrack)")
    print("=" * 62); print()

    sync_tests = [
        test_config_not_ready_when_frames_blank,
        test_config_ready_when_enabled_and_frames_set,
        test_check_reports_co_motion_when_transform_unchanged,
        test_check_reports_no_co_motion_when_object_stayed_behind,
    ]
    async_tests = [
        test_verify_optitrack_ready_property,
        test_verify_confirms_success_on_stable_relative_transform,
        test_verify_fails_when_object_did_not_follow_gripper,
        test_verify_fails_when_transform_unavailable_before_lift,
        test_verify_fails_when_transform_lost_after_lift,
        test_verify_propagates_carry_move_failure_as_is,
        test_verify_returns_structured_error_when_not_configured,
        test_verify_never_moves_arm_when_before_lookup_fails,
    ]

    failed = 0
    for t in sync_tests:
        try:
            t()
        except Exception:
            import traceback
            print(f"✗ {t.__name__}: FAILED")
            traceback.print_exc()
            failed += 1
    for t in async_tests:
        try:
            await t()
        except Exception:
            import traceback
            print(f"✗ {t.__name__}: FAILED")
            traceback.print_exc()
            failed += 1

    print()
    print("=" * 62)
    total = len(sync_tests) + len(async_tests)
    if failed:
        print(f"{failed}/{total} FALHARAM.")
    else:
        print(f"Todos os {total} testes passaram.")
    print("=" * 62)
    return failed


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))


def test_frame_for_picks_object_frame_by_name():
    cfg = OptiTrackConfig(enabled=True, gripper_frame="g", object_frame="",
                          object_frames={"box": "spot_opt_box", "pipe": "spot_opt_pipe"})
    assert cfg.ready
    assert cfg.frame_for("white box") == "spot_opt_box"
    assert cfg.frame_for("Blue Pipe") == "spot_opt_pipe"
    assert cfg.frame_for("red cube") == ""
    assert cfg.frame_for(None) == ""


def test_frame_for_falls_back_to_object_frame():
    cfg = OptiTrackConfig(enabled=True, gripper_frame="g", object_frame="o")
    assert cfg.frame_for("anything") == "o"
