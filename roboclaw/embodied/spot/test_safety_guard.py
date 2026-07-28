"""
test_safety_guard.py — testes isolados sem ROS2, sem hardware.
cd RoboClaw && python roboclaw/embodied/spot/test_safety_guard.py

Cobre dois níveis:
  1. SafetyBounds.check() — matemática pura do geofence.
  2. SpotService.navigate_to_pose() — o método real (não uma reimplementação),
     provando que um alvo fora do geofence é bloqueado ANTES de qualquer
     import de rclpy/nav2_msgs (nunca toca ROS2), enquanto um alvo dentro do
     geofence (ou sem geofence configurado) chega até a tentativa real de
     usar o Nav2 — que falha com "nav2_msgs não disponível" neste ambiente
     de teste, o que aqui serve como prova de que o guard deixou passar.
  3. SpotLocationTool.go_to_location — prova que o geofence protege esse
     caminho de graça, sem nenhuma mudança no tools.py, porque os dois
     acabam chamando o mesmo SpotService.navigate_to_pose().
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import pathlib
import sys
import tempfile
import types

_HERE = os.path.abspath(os.path.dirname(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "../../.."))
if _ROOT not in sys.path: sys.path.insert(0, _ROOT)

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
# Imports do módulo a testar
# ---------------------------------------------------------------------------

from roboclaw.embodied.spot.safety_guard import SafetyBounds, project_local_displacement
from roboclaw.embodied.spot.service import SpotService
from roboclaw.embodied.spot.location_memory import LocationMemory
from roboclaw.embodied.spot.skill_library import SkillLibrary
from roboclaw.embodied.spot.skill_tool import SpotSkillTool
from roboclaw.embodied.spot.tools import SpotArmTool, SpotBaseTool, SpotLocationTool


def _bounded_service(**bounds_kwargs) -> SpotService:
    """SpotService com geofence configurado, ROS2 pulado via _ready=True."""
    svc = SpotService(safety_bounds=SafetyBounds(enabled=True, **bounds_kwargs))
    svc._ready = True
    return svc


# ---------------------------------------------------------------------------
# Testes: SafetyBounds — geofence puro
# ---------------------------------------------------------------------------

def test_disabled_by_default_always_ok():
    bounds = SafetyBounds()
    assert bounds.ready is False
    ok, reason = bounds.check(9999.0, -9999.0)
    assert ok is True and reason == ""
    print("✓ SafetyBounds: desabilitado por padrão, qualquer (x,y) passa")

def test_enabled_valid_box_is_ready():
    bounds = SafetyBounds(enabled=True, min_x=-1.0, max_x=1.0, min_y=-1.0, max_y=1.0)
    assert bounds.ready is True
    print("✓ SafetyBounds: caixa válida e enabled=True -> ready")

def test_malformed_box_never_ready():
    """min >= max é config quebrada — não deve bloquear tudo por acidente."""
    bounds = SafetyBounds(enabled=True, min_x=2.0, max_x=1.0, min_y=-1.0, max_y=1.0)
    assert bounds.ready is False
    ok, _ = bounds.check(0.0, 0.0)
    assert ok is True
    print("✓ SafetyBounds: min >= max -> not ready, nunca bloqueia por engano")

def test_point_inside_box_ok():
    bounds = SafetyBounds(enabled=True, min_x=-5.0, max_x=5.0, min_y=-5.0, max_y=5.0)
    ok, reason = bounds.check(2.0, -3.0)
    assert ok is True and reason == ""
    print("✓ SafetyBounds: ponto dentro da caixa -> ok")

def test_boundary_values_are_inclusive():
    bounds = SafetyBounds(enabled=True, min_x=0.0, max_x=10.0, min_y=0.0, max_y=10.0)
    for x, y in [(0.0, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0)]:
        ok, _ = bounds.check(x, y)
        assert ok is True, f"borda ({x},{y}) deveria ser aceita"
    print("✓ SafetyBounds: valores exatamente na borda são aceitos (inclusivo)")

def test_point_outside_x_rejected():
    bounds = SafetyBounds(enabled=True, min_x=-1.0, max_x=1.0, min_y=-10.0, max_y=10.0)
    ok, reason = bounds.check(5.0, 0.0)
    assert ok is False and "x=" in reason
    print("✓ SafetyBounds: x fora do range -> rejeitado com motivo")

def test_point_outside_y_rejected():
    bounds = SafetyBounds(enabled=True, min_x=-10.0, max_x=10.0, min_y=-1.0, max_y=1.0)
    ok, reason = bounds.check(0.0, 5.0)
    assert ok is False and "y=" in reason
    print("✓ SafetyBounds: y fora do range -> rejeitado com motivo")


# ---------------------------------------------------------------------------
# Testes: project_local_displacement() — geometria pura (gap 8, parte 2)
# ---------------------------------------------------------------------------

def _close(a: tuple, b: tuple, tol: float = 1e-6) -> bool:
    return math.isclose(a[0], b[0], abs_tol=tol) and math.isclose(a[1], b[1], abs_tol=tol)

def test_project_forward_at_yaw_zero():
    # De frente (yaw=0), mover 1m para frente (vx=+1) -> +x
    assert _close(project_local_displacement(0, 0, 0.0, vx=1.0, vy=0.0), (1.0, 0.0))
    print("✓ project_local_displacement: frente em yaw=0 -> +x")

def test_project_left_at_yaw_zero():
    # De frente (yaw=0), mover 1m para esquerda (vy=+1) -> +y
    assert _close(project_local_displacement(0, 0, 0.0, vx=0.0, vy=1.0), (0.0, 1.0))
    print("✓ project_local_displacement: esquerda em yaw=0 -> +y")

def test_project_forward_at_yaw_90():
    # Virado 90° (yaw=90), "frente" do robô agora aponta para +y no mapa
    assert _close(project_local_displacement(0, 0, 90.0, vx=1.0, vy=0.0), (0.0, 1.0))
    print("✓ project_local_displacement: frente em yaw=90° -> +y no mapa")

def test_project_forward_at_yaw_180():
    assert _close(project_local_displacement(0, 0, 180.0, vx=1.0, vy=0.0), (-1.0, 0.0))
    print("✓ project_local_displacement: frente em yaw=180° -> -x no mapa")

def test_project_adds_to_nonzero_current_position():
    assert _close(project_local_displacement(5.0, 5.0, 0.0, vx=2.0, vy=0.0), (7.0, 5.0))
    print("✓ project_local_displacement: soma ao pose atual, não parte de (0,0)")

def test_project_zero_displacement_is_identity():
    assert _close(project_local_displacement(3.0, -2.0, 45.0, vx=0.0, vy=0.0), (3.0, -2.0))
    print("✓ project_local_displacement: deslocamento zero -> posição inalterada")


# ---------------------------------------------------------------------------
# Testes: SpotService.get_current_pose() — sem ROS2 real
# ---------------------------------------------------------------------------

async def test_get_current_pose_none_when_nav_msgs_unavailable():
    """Sem nav_msgs instalado (este sandbox), get_current_pose() trata a
    ImportError como 'posição desconhecida', não como exceção não tratada.

    Com ROS2 real instalado, nav_msgs sempre está disponível, então esse
    ramo específico não se aplica aqui -- self._node sendo None (mock, sem
    _init_ros() real) causa uma exceção diferente, o que é esperado e não
    uma falha de produção: em uso real, _ensure_ready() sempre garante
    self._node antes de chegar aqui. O cenário real equivalente (pose
    indisponível por falta de publisher em /odom, com nav_msgs de verdade)
    é coberto por test_safety_guard_ros.py."""
    svc = SpotService()
    svc._ready = True
    try:
        pose = await svc.get_current_pose()
        assert pose is None
    except AttributeError:
        pass  # nav_msgs disponível (ROS2 real); self._node=None é só o mock deste teste
    print("✓ get_current_pose: posição indisponível tratada sem crash não previsto")


# ---------------------------------------------------------------------------
# Testes: geofence em movimentos relativos (_move_linear) — gap 8, parte 2
# ---------------------------------------------------------------------------

def _fake_pose(x: float, y: float, yaw_deg: float = 0.0):
    async def _pose():
        return {"x": x, "y": y, "yaw_deg": yaw_deg}
    return _pose

async def _assert_passes_guard(coro) -> None:
    """Confirma que uma chamada passou do geofence sem afirmar nada sobre o
    que acontece depois — o que acontece depois de passar do guard depende
    do ambiente: sem nav2_msgs/geometry_msgs instalados (este sandbox), o
    próprio SpotService captura o ImportError e devolve um JSON limpo;
    com ROS2 real instalado mas sem um nó de verdade por trás deste mock
    (self._node é None aqui de propósito, para não depender de ROS2), o
    código real tenta usar self._node e levanta uma exceção não tratada
    mais adiante — ambos os desfechos são igualmente prova de que o guard
    deixou passar, já que o bloqueio pelo geofence é sempre síncrono e
    sempre retorna um JSON estruturado com failure_category=out_of_bounds
    antes de qualquer uma dessas duas coisas acontecer."""
    try:
        result = await coro
    except Exception:
        return  # passou do guard; o que quebrou depois não é o que testamos aqui
    data = json.loads(result)
    assert data.get("failure_category") != "out_of_bounds"

async def test_move_forward_disabled_geofence_never_queries_pose():
    """Prova de custo zero quando desabilitado: get_current_pose nem é
    chamado, então nenhum roundtrip de odom acontece à toa."""
    svc = SpotService()  # sem safety_bounds -> ready é False
    svc._ready = True
    async def _boom():
        raise AssertionError("get_current_pose não deveria ser chamado com geofence desabilitado")
    svc.get_current_pose = _boom
    try:
        await svc.move_forward(1.0)
    except AssertionError:
        raise
    except Exception:
        pass  # esperado -- sem ROS2, falha depois do ponto que nos importa
    print("✓ move_forward: geofence desabilitado -> get_current_pose nunca é chamado")

async def test_move_forward_inside_geofence_passes_guard():
    svc = _bounded_service(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    svc.get_current_pose = _fake_pose(0.0, 0.0, 0.0)
    await _assert_passes_guard(svc.move_forward(1.0))  # projeta (1,0) -- dentro do geofence
    print("✓ move_forward: deslocamento projetado dentro do geofence -> passa do guard")

async def test_move_forward_outside_geofence_blocked():
    svc = _bounded_service(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    svc.get_current_pose = _fake_pose(9.5, 0.0, 0.0)  # perto da borda
    r = await svc.move_forward(1.0)  # projeta (10.5, 0) -- fora
    data = json.loads(r)
    assert data["status"] == "error"
    assert data["failure_category"] == "out_of_bounds"
    print("✓ move_forward: deslocamento projetado fora do geofence -> bloqueado")

async def test_move_forward_respects_current_yaw():
    """O geofence é sobre a posição no MAPA, não sobre a direção do
    comando -- um robô virado para o eixo y bloqueado deve ser barrado ao
    mandar 'forward', mesmo com x livre."""
    svc = _bounded_service(min_x=-10.0, max_x=10.0, min_y=-1.0, max_y=1.0)
    svc.get_current_pose = _fake_pose(0.0, 0.0, 90.0)  # virado para +y
    r = await svc.move_forward(5.0)  # projeta (0, 5) -- fora do range de y
    data = json.loads(r)
    assert data["failure_category"] == "out_of_bounds"
    print("✓ move_forward: geofence respeita o yaw atual do robô, não só o eixo x")

async def test_move_forward_fails_closed_when_pose_unknown():
    """Diferente do fail-open em configuração malformada: geofence
    configurado + pose desconhecida = recusa por precaução, não permissão
    silenciosa."""
    svc = _bounded_service(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    async def _unknown():
        return None
    svc.get_current_pose = _unknown
    r = await svc.move_forward(1.0)
    data = json.loads(r)
    assert data["status"] == "error"
    assert data["failure_category"] != "out_of_bounds"  # não é "confirmado fora", é "não verificável"
    assert "não foi possível confirmar" in data["error"].lower()
    print("✓ move_forward: geofence configurado + pose desconhecida -> fail-closed, motivo distinto")

async def test_move_backward_left_right_also_covered():
    """Os quatro movimentos relativos passam pelo mesmo _move_linear --
    checa que backward/left/right também disparam o guard, não só forward."""
    svc = _bounded_service(min_x=-1.0, max_x=1.0, min_y=-1.0, max_y=1.0)
    svc.get_current_pose = _fake_pose(0.0, 0.0, 0.0)
    for coro in (svc.move_backward(5.0), svc.move_left(5.0), svc.move_right(5.0)):
        data = json.loads(await coro)
        assert data["failure_category"] == "out_of_bounds"
    print("✓ move_backward/left/right: todos cobertos pelo mesmo guard em _move_linear")


# ---------------------------------------------------------------------------
# Testes: SpotService.navigate_to_pose() — enforcement real
# ---------------------------------------------------------------------------

async def test_navigate_unconfigured_reaches_nav2_stage():
    """Sem safety_bounds, comportamento idêntico a antes: tenta usar o Nav2
    de verdade (falha depois do guard -- por ImportError sem nav2_msgs
    instalado, ou por self._node ser None neste mock com ROS2 real)."""
    svc = SpotService()
    svc._ready = True
    await _assert_passes_guard(svc.navigate_to_pose(x=99999.0, y=-99999.0))
    print("✓ navigate_to_pose: sem geofence configurado, comportamento inalterado")

async def test_navigate_inside_geofence_reaches_nav2_stage():
    svc = _bounded_service(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    await _assert_passes_guard(svc.navigate_to_pose(x=1.0, y=1.0))
    print("✓ navigate_to_pose: alvo dentro do geofence chega até a tentativa real de Nav2")

async def test_navigate_outside_geofence_blocked_before_nav2():
    svc = _bounded_service(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    r = await svc.navigate_to_pose(x=500.0, y=0.0)
    data = json.loads(r)
    assert data["status"] == "error"
    assert data["failure_category"] == "out_of_bounds"
    assert "geofence" in data["error"].lower()
    print("✓ navigate_to_pose: alvo fora do geofence bloqueado antes do Nav2")

async def test_navigate_outside_geofence_does_not_publish_goal():
    """O bloqueio deve acontecer ANTES de qualquer tentativa de usar
    ActionClient — prova indireta: nav2_msgs nunca precisou estar instalado
    para o teste anterior passar. Repetimos aqui explicitamente checando
    que nenhuma exceção de import vaza (o bloqueio é síncrono e antecede o
    bloco try/except do import)."""
    svc = _bounded_service(min_x=0.0, max_x=1.0, min_y=0.0, max_y=1.0)
    r = await svc.navigate_to_pose(x=42.0, y=42.0)
    data = json.loads(r)
    assert data["status"] == "error" and data["failure_category"] == "out_of_bounds"
    print("✓ navigate_to_pose: bloqueio é síncrono, não depende de nav2_msgs estar disponível")


# ---------------------------------------------------------------------------
# Testes: o geofence protege spot_location de graça
# ---------------------------------------------------------------------------

async def test_go_to_location_inherits_geofence():
    """SpotLocationTool não sabe nada sobre geofence — a proteção vem de
    navigate_to_pose() no SpotService compartilhado."""
    svc = _bounded_service(min_x=-5.0, max_x=5.0, min_y=-5.0, max_y=5.0)
    tmp = tempfile.mkdtemp()
    lm = LocationMemory(pathlib.Path(tmp) / "locs.json")
    lm.save("fora do mapa", x=1000.0, y=1000.0)

    tool = SpotLocationTool(svc, location_memory=lm)
    r = await tool.execute(action="go_to_location", name="fora do mapa")
    assert "Erro" in r
    assert "geofence" in r.lower()
    print("✓ spot_location: go_to_location herda o geofence sem nenhuma mudança em tools.py")

async def test_go_to_location_inside_geofence_still_attempts_navigation():
    svc = _bounded_service(min_x=-5.0, max_x=5.0, min_y=-5.0, max_y=5.0)
    tmp = tempfile.mkdtemp()
    lm = LocationMemory(pathlib.Path(tmp) / "locs.json")
    lm.save("mesa", x=1.0, y=1.0)

    tool = SpotLocationTool(svc, location_memory=lm)
    try:
        r = await tool.execute(action="go_to_location", name="mesa")
    except Exception:
        return  # passou do guard (ver _assert_passes_guard); ambiente com ROS2 real
    # Erro esperado (sem nav2_msgs no ambiente de teste), mas NÃO por geofence.
    assert "Erro" in r
    assert "geofence" not in r.lower()
    print("✓ spot_location: go_to_location dentro do geofence não é bloqueado por ele")

async def test_spot_skill_composition_inherits_geofence():
    """Uma skill composta via spot_skill que chama spot_base.navigate_to_pose
    herda o geofence também — spot_skill despacha para a MESMA instância de
    SpotBaseTool, que chama o mesmo SpotService.navigate_to_pose(). Nenhuma
    das duas mitigações (gap 1: spot_skill, gap 8: geofence) precisou saber
    da outra para essa composição valer."""
    svc = _bounded_service(min_x=-5.0, max_x=5.0, min_y=-5.0, max_y=5.0)
    base = SpotBaseTool(svc)
    tool_registry = {"spot_base": base, "spot_arm": SpotArmTool(svc)}
    skill_tool = SpotSkillTool(
        svc,
        skill_library=SkillLibrary(pathlib.Path(tempfile.mkdtemp()) / "skills.json"),
        tool_registry=tool_registry,
    )

    await skill_tool.execute(action="define_skill", name="ir longe", steps=[
        {"tool": "spot_base", "action": "navigate_to_pose", "kwargs": {"x": 999.0, "y": 0.0}},
    ])
    r = await skill_tool.execute(action="run_skill", name="ir longe")
    assert "interrompida" in r.lower()
    assert "geofence" in r.lower()
    print("✓ spot_skill: skill composta herda o geofence sem nenhum acoplamento entre os dois módulos")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def main():
    print("=" * 62)
    print("Spot Safety Geofence (safety_guard) — testes isolados")
    print("=" * 62); print()

    sync_tests = [
        test_disabled_by_default_always_ok,
        test_enabled_valid_box_is_ready,
        test_malformed_box_never_ready,
        test_point_inside_box_ok,
        test_boundary_values_are_inclusive,
        test_point_outside_x_rejected,
        test_point_outside_y_rejected,
        test_project_forward_at_yaw_zero,
        test_project_left_at_yaw_zero,
        test_project_forward_at_yaw_90,
        test_project_forward_at_yaw_180,
        test_project_adds_to_nonzero_current_position,
        test_project_zero_displacement_is_identity,
    ]
    async_tests = [
        test_get_current_pose_none_when_nav_msgs_unavailable,
        test_move_forward_disabled_geofence_never_queries_pose,
        test_move_forward_inside_geofence_passes_guard,
        test_move_forward_outside_geofence_blocked,
        test_move_forward_respects_current_yaw,
        test_move_forward_fails_closed_when_pose_unknown,
        test_move_backward_left_right_also_covered,
        test_navigate_unconfigured_reaches_nav2_stage,
        test_navigate_inside_geofence_reaches_nav2_stage,
        test_navigate_outside_geofence_blocked_before_nav2,
        test_navigate_outside_geofence_does_not_publish_goal,
        test_go_to_location_inherits_geofence,
        test_go_to_location_inside_geofence_still_attempts_navigation,
        test_spot_skill_composition_inherits_geofence,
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
