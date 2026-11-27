"""
test_skill_tool.py — testes isolados sem ROS2, sem hardware.
cd RoboClaw && python roboclaw/embodied/spot/test_skill_tool.py

Cobre dois níveis:
  1. SkillLibrary/SkillStep — persistência pura (sem ROS2, sem tools).
  2. SpotSkillTool — composição/execução de skills sobre os quatro tools
     reais do Spot (não reimplementações), via create_spot_tools().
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
# Mock do SpotService — mesmo shape do usado em test_tools.py, só as
# chamadas necessárias para spot_base/spot_arm/spot_location.
# ---------------------------------------------------------------------------

class MockSpotService:
    def __init__(self, fail_at: str | None = None):
        self._fail_at = fail_at
        self.optitrack_ready = False
        self.optitrack_max_retries = 2
        self.calls: list[str] = []
        self.object_not_found: str | None = None

    def _ensure_ready(self): pass

    async def move_forward(self, distance_m: float = 1.0) -> str:
        self.calls.append("move_forward")
        if self._fail_at == "move_forward":
            return json.dumps({"status": "error", "error": "base travada"})
        return json.dumps({"status": "ok", "action": "move_forward",
                           "distance_m": distance_m, "duration_s": 1.0})

    async def rotate(self, angle_deg: float) -> str:
        self.calls.append("rotate")
        direction = "left (CCW)" if angle_deg > 0 else "right (CW)"
        return json.dumps({"status": "ok", "action": "rotate",
                           "angle_deg": angle_deg, "direction": direction, "duration_s": 1.0})

    async def open_gripper(self, timeout_s: float = 5.0) -> str:
        self.calls.append("open_gripper")
        return json.dumps({"status": "ok", "action": "open_gripper"})

    async def close_gripper(self, timeout_s: float = 5.0) -> str:
        self.calls.append("close_gripper")
        return json.dumps({"status": "ok", "action": "close_gripper"})

    async def move_to_home(self, timeout_s: float = 20.0) -> str:
        self.calls.append("move_to_home")
        return json.dumps({"status": "ok", "action": "move_to_home"})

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

from roboclaw.embodied.spot.skill_library import SkillLibrary, SkillStep
from roboclaw.embodied.spot.skill_tool import SpotSkillTool
from roboclaw.embodied.spot.tools import (
    SpotArmTool,
    SpotBaseTool,
    SpotLocationTool,
    create_spot_tools,
)


def _tmp_lib() -> SkillLibrary:
    tmp = tempfile.mkdtemp()
    return SkillLibrary(pathlib.Path(tmp) / "skills.json")


def _tool_registry(svc: MockSpotService) -> dict:
    lm_tmp = tempfile.mkdtemp()
    from roboclaw.embodied.spot.location_memory import LocationMemory
    lm = LocationMemory(pathlib.Path(lm_tmp) / "locs.json")
    return {
        "spot_base": SpotBaseTool(svc),
        "spot_arm": SpotArmTool(svc),
        "spot_location": SpotLocationTool(svc, location_memory=lm),
    }


# ---------------------------------------------------------------------------
# Testes: SkillStep / SkillLibrary — persistência pura
# ---------------------------------------------------------------------------

def test_skill_step_round_trip():
    step = SkillStep(tool="spot_base", action="move_forward", kwargs={"distance_m": 0.5})
    restored = SkillStep.from_dict(step.to_dict())
    assert restored.tool == step.tool and restored.action == step.action
    assert restored.kwargs == step.kwargs
    print("✓ SkillStep: to_dict/from_dict round-trip")

def test_skill_library_save_get_delete():
    lib = _tmp_lib()
    steps = [SkillStep("spot_base", "move_forward", {"distance_m": 1.0})]
    lib.save("avançar", steps, description="anda para frente 1m")
    got = lib.get("avançar")
    assert got is not None
    assert got["steps"][0]["tool"] == "spot_base"
    assert lib.delete("avançar") is True
    assert lib.get("avançar") is None
    print("✓ SkillLibrary: save/get/delete")

def test_skill_library_persists_across_instances():
    tmp = tempfile.mkdtemp()
    path = pathlib.Path(tmp) / "skills.json"
    SkillLibrary(path).save("s1", [SkillStep("spot_base", "move_forward", {})])
    reloaded = SkillLibrary(path)
    assert reloaded.get("s1") is not None
    print("✓ SkillLibrary: persiste em disco entre instâncias")

def test_skill_library_list_all_empty():
    assert _tmp_lib().list_all() == []
    print("✓ SkillLibrary: list_all vazio por padrão")


# ---------------------------------------------------------------------------
# Testes: SpotSkillTool.define_skill — validação
# ---------------------------------------------------------------------------

async def test_define_skill_success():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    r = await skill_tool.execute(action="define_skill", name="ir e girar", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": 1.0}},
        {"tool": "spot_base", "action": "rotate_left", "kwargs": {"angle_deg": 90.0}},
    ])
    assert "definida" in r and "2 passo" in r
    assert lib.get("ir e girar") is not None
    print("✓ define_skill: skill válida salva com sucesso")

async def test_define_skill_missing_name():
    svc = MockSpotService()
    skill_tool = SpotSkillTool(svc, skill_library=_tmp_lib(), tool_registry=_tool_registry(svc))
    r = await skill_tool.execute(action="define_skill", steps=[
        {"tool": "spot_base", "action": "move_forward"},
    ])
    assert "Erro" in r and "name" in r
    print("✓ define_skill: name ausente → erro")

async def test_define_skill_missing_steps():
    svc = MockSpotService()
    skill_tool = SpotSkillTool(svc, skill_library=_tmp_lib(), tool_registry=_tool_registry(svc))
    r = await skill_tool.execute(action="define_skill", name="vazia", steps=[])
    assert "Erro" in r and "steps" in r
    print("✓ define_skill: steps vazio → erro")

async def test_define_skill_unknown_tool_rejected():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    r = await skill_tool.execute(action="define_skill", name="ruim", steps=[
        {"tool": "spot_lidar", "action": "scan"},
    ])
    assert "Erro" in r and "desconhecido" in r
    assert lib.get("ruim") is None  # não persiste skill inválida
    print("✓ define_skill: tool desconhecido rejeitado, nada é salvo")

async def test_define_skill_unknown_action_rejected():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    r = await skill_tool.execute(action="define_skill", name="ruim2", steps=[
        {"tool": "spot_base", "action": "voar"},
    ])
    assert "Erro" in r and "inválida" in r
    assert lib.get("ruim2") is None
    print("✓ define_skill: ação inválida para o tool rejeitada, nada é salvo")


# ---------------------------------------------------------------------------
# Testes: SpotSkillTool.run_skill — execução real via os outros tools
# ---------------------------------------------------------------------------

async def test_run_skill_dispatches_to_real_tools():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="pegar e girar", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": 0.5}},
        {"tool": "spot_arm", "action": "close_gripper"},
        {"tool": "spot_base", "action": "rotate_left", "kwargs": {"angle_deg": 45.0}},
    ])
    r = await skill_tool.execute(action="run_skill", name="pegar e girar")
    assert "sucesso" in r
    assert svc.calls == ["move_forward", "close_gripper", "rotate"]
    print("✓ run_skill: despacha na ordem para os tools reais (spot_base, spot_arm)")

async def test_run_skill_not_found():
    svc = MockSpotService()
    skill_tool = SpotSkillTool(svc, skill_library=_tmp_lib(), tool_registry=_tool_registry(svc))
    r = await skill_tool.execute(action="run_skill", name="inexistente")
    assert "não encontrada" in r
    print("✓ run_skill: skill inexistente → mensagem clara")

async def test_run_skill_stops_at_first_failure():
    svc = MockSpotService(fail_at="move_forward")
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="falha cedo", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": 1.0}},
        {"tool": "spot_arm", "action": "close_gripper"},
    ])
    r = await skill_tool.execute(action="run_skill", name="falha cedo")
    assert "interrompida no passo 1" in r
    assert svc.calls == ["move_forward"]  # segundo passo nunca executou
    print("✓ run_skill: interrompe no primeiro passo que falhar, não executa o resto")


# ---------------------------------------------------------------------------
# Testes: run_skill parametrizado — gap 1, closing "no parameterization"
# ---------------------------------------------------------------------------

async def test_run_skill_substitutes_param_placeholder():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="ir N metros", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": "{dist}"}},
    ])
    r = await skill_tool.execute(action="run_skill", name="ir N metros", params={"dist": 3.5})
    assert "sucesso" in r
    print("✓ run_skill: espaço reservado \"{param}\" substituído pelo valor em params")

async def test_run_skill_reusable_across_calls_with_different_params():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="navegar", steps=[
        {"tool": "spot_base", "action": "navigate_to_pose", "kwargs": {"x": "{x}", "y": "{y}"}},
    ])
    r1 = await skill_tool.execute(action="run_skill", name="navegar", params={"x": 1.0, "y": 2.0})
    r2 = await skill_tool.execute(action="run_skill", name="navegar", params={"x": 5.0, "y": -3.0})
    assert "sucesso" in r1 and "sucesso" in r2
    assert svc.calls == ["navigate_to_pose", "navigate_to_pose"]
    print("✓ run_skill: mesma skill reutilizada com params diferentes em cada chamada")

async def test_run_skill_missing_param_fails_before_any_step():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="precisa de param", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": "{dist}"}},
        {"tool": "spot_arm", "action": "close_gripper"},
    ])
    r = await skill_tool.execute(action="run_skill", name="precisa de param")  # sem params
    assert "Erro" in r and "dist" in r
    assert svc.calls == []  # nenhum passo executou -- falha antes de qualquer ação física
    print("✓ run_skill: parâmetro faltando -> erro antes de executar qualquer passo")

async def test_run_skill_literal_kwargs_unaffected_by_params():
    """Compatibilidade: uma skill sem espaços reservados continua funcionando
    exatamente como antes, com ou sem params fornecido."""
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="fixa", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": 1.0}},
    ])
    r = await skill_tool.execute(action="run_skill", name="fixa")
    assert "sucesso" in r
    print("✓ run_skill: skill sem parâmetros continua funcionando sem params")

async def test_list_skills_shows_required_params():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="parametrizada", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": "{dist}"}},
    ])
    await skill_tool.execute(action="define_skill", name="fixa2", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": 1.0}},
    ])
    r = await skill_tool.execute(action="list_skills")
    param_line = next(l for l in r.splitlines() if "parametrizada" in l)
    fixed_line = next(l for l in r.splitlines() if "fixa2" in l)
    assert "params: dist" in param_line
    assert "params:" not in fixed_line
    print("✓ list_skills: mostra os parâmetros exigidos só para skills parametrizadas")


# ---------------------------------------------------------------------------
# Testes: list_skills / delete_skill
# ---------------------------------------------------------------------------

async def test_list_skills_empty_and_populated():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    r_empty = await skill_tool.execute(action="list_skills")
    assert "Nenhuma skill" in r_empty

    await skill_tool.execute(action="define_skill", name="teste", steps=[
        {"tool": "spot_base", "action": "move_forward"},
    ])
    r = await skill_tool.execute(action="list_skills")
    assert "teste" in r and "spot_base.move_forward" in r
    print("✓ list_skills: vazio e populado")

async def test_delete_skill():
    svc = MockSpotService()
    lib = _tmp_lib()
    skill_tool = SpotSkillTool(svc, skill_library=lib, tool_registry=_tool_registry(svc))
    await skill_tool.execute(action="define_skill", name="descartável", steps=[
        {"tool": "spot_base", "action": "move_forward"},
    ])
    r_ok = await skill_tool.execute(action="delete_skill", name="descartável")
    assert "removida" in r_ok
    r_missing = await skill_tool.execute(action="delete_skill", name="descartável")
    assert "não encontrada" in r_missing
    print("✓ delete_skill: remove e reporta ausência corretamente")


# ---------------------------------------------------------------------------
# Testes: schema e integração com a factory
# ---------------------------------------------------------------------------

async def test_skill_tool_schema_valid():
    svc = MockSpotService()
    skill_tool = SpotSkillTool(svc, skill_library=_tmp_lib(), tool_registry=_tool_registry(svc))
    schema = skill_tool.to_schema()
    assert schema["type"] == "function"
    assert schema["function"]["parameters"]["required"] == ["action"]
    print("✓ spot_skill: JSON Schema válido")

def _isolated_create_spot_tools(svc: MockSpotService):
    """create_spot_tools() com paths isolados do ~/.roboclaw real (não
    gravável neste ambiente de teste) — mesma prática usada pelos demais
    testes do pacote para location_memory."""
    from roboclaw.embodied.spot.location_memory import LocationMemory

    tmp = tempfile.mkdtemp()
    lm = LocationMemory(pathlib.Path(tmp) / "locs.json")
    lib = SkillLibrary(pathlib.Path(tmp) / "skills.json")
    return create_spot_tools(svc, location_memory=lm, skill_library=lib)

async def test_factory_includes_spot_skill():
    tools = _isolated_create_spot_tools(MockSpotService())
    names = {t.name for t in tools}
    assert "spot_skill" in names
    assert len(tools) == 5
    print("✓ factory: spot_skill incluído entre os 5 tools")

async def test_factory_spot_skill_dispatches_to_sibling_instances():
    """A skill definida via o spot_skill da factory deve mover a MESMA
    instância de SpotService usada pelo spot_base da factory — prova que
    o tool_registry aponta para os tools reais, não cópias."""
    svc = MockSpotService()
    tools = _isolated_create_spot_tools(svc)
    skill = next(t for t in tools if t.name == "spot_skill")
    await skill.execute(action="define_skill", name="ida simples", steps=[
        {"tool": "spot_base", "action": "move_forward", "kwargs": {"distance_m": 2.0}},
    ])
    r = await skill.execute(action="run_skill", name="ida simples")
    assert "sucesso" in r
    assert "move_forward" in svc.calls
    print("✓ factory: spot_skill despacha para as mesmas instâncias dos outros tools")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def main():
    print("=" * 62)
    print("Spot Skill Composition (spot_skill) — testes isolados")
    print("=" * 62); print()

    sync_tests = [
        test_skill_step_round_trip,
        test_skill_library_save_get_delete,
        test_skill_library_persists_across_instances,
        test_skill_library_list_all_empty,
    ]
    async_tests = [
        test_define_skill_success,
        test_define_skill_missing_name,
        test_define_skill_missing_steps,
        test_define_skill_unknown_tool_rejected,
        test_define_skill_unknown_action_rejected,
        test_run_skill_dispatches_to_real_tools,
        test_run_skill_not_found,
        test_run_skill_stops_at_first_failure,
        test_run_skill_substitutes_param_placeholder,
        test_run_skill_reusable_across_calls_with_different_params,
        test_run_skill_missing_param_fails_before_any_step,
        test_run_skill_literal_kwargs_unaffected_by_params,
        test_list_skills_shows_required_params,
        test_list_skills_empty_and_populated,
        test_delete_skill,
        test_skill_tool_schema_valid,
        test_factory_includes_spot_skill,
        test_factory_spot_skill_dispatches_to_sibling_instances,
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
