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

from roboclaw.embodied.spot.safety_guard import SafetyBounds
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
# Testes: SpotService.navigate_to_pose() — enforcement real
# ---------------------------------------------------------------------------

async def test_navigate_unconfigured_reaches_nav2_stage():
    """Sem safety_bounds, comportamento idêntico a antes: tenta usar o Nav2
    de verdade (que falha aqui por falta de nav2_msgs, não pelo guard)."""
    svc = SpotService()
    svc._ready = True
    r = await svc.navigate_to_pose(x=99999.0, y=-99999.0)
    data = json.loads(r)
    assert data["status"] == "error"
    assert data["failure_category"] != "out_of_bounds"
    print("✓ navigate_to_pose: sem geofence configurado, comportamento inalterado")

async def test_navigate_inside_geofence_reaches_nav2_stage():
    svc = _bounded_service(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    r = await svc.navigate_to_pose(x=1.0, y=1.0)
    data = json.loads(r)
    assert data["status"] == "error"
    assert data["failure_category"] != "out_of_bounds"  # passou do guard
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
    r = await tool.execute(action="go_to_location", name="mesa")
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
    ]
    async_tests = [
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
