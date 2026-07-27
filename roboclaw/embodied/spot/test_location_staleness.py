"""
test_location_staleness.py — testes isolados sem ROS2, sem hardware.
cd RoboClaw && python roboclaw/embodied/spot/test_location_staleness.py

Cobre três níveis:
  1. StalenessPolicy.is_stale() — matemática pura de idade.
  2. LocationMemory — last_verified_at em save()/mark_verified().
  3. SpotLocationTool — go_to_location avisando sobre lugares desatualizados,
     confirm_location resetando o relógio, list_locations mostrando o
     indicador de staleness.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import time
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

from roboclaw.embodied.spot.location_memory import LocationMemory
from roboclaw.embodied.spot.location_staleness import StalenessPolicy
from roboclaw.embodied.spot.tools import SpotLocationTool


class MockSpotService:
    def __init__(self, camera_available: bool = True):
        self.calls: list[str] = []
        self._camera_available = camera_available

    def _ensure_ready(self): pass

    def get_camera_jpeg_b64(self, quality: int = 80) -> str | None:
        return "ZmFrZS1qcGVn" if self._camera_available else None  # base64("fake-jpeg")

    async def get_current_pose(self) -> dict | None:
        return {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}

    async def navigate_to_pose(self, x, y, yaw_deg=0.0, frame_id="map", timeout_s=60.0) -> str:
        self.calls.append("navigate_to_pose")
        return json.dumps({"status": "ok", "action": "navigate_to_pose",
                           "target": {"x": x, "y": y, "yaw_deg": yaw_deg}})


def _tmp_location_memory() -> LocationMemory:
    return LocationMemory(pathlib.Path(tempfile.mkdtemp()) / "locs.json")


def _age_location(lm: LocationMemory, name: str, hours_ago: float) -> None:
    """Simula um lugar salvo há `hours_ago` horas, sem esperar de verdade."""
    key = name.lower().strip()
    lm._data[key]["last_verified_at"] = time.time() - hours_ago * 3600
    lm._persist()


# ---------------------------------------------------------------------------
# Testes: StalenessPolicy — matemática pura
# ---------------------------------------------------------------------------

def test_disabled_by_default_never_stale():
    policy = StalenessPolicy()
    assert policy.ready is False
    assert policy.is_stale(0.0) is False  # epoch 0 -- "infinitamente" velho, ainda assim False
    print("✓ StalenessPolicy: desabilitado por padrão, nunca stale")

def test_enabled_ready_when_max_age_positive():
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    assert policy.ready is True
    print("✓ StalenessPolicy: enabled + max_age_hours>0 -> ready")

def test_zero_max_age_never_ready():
    policy = StalenessPolicy(enabled=True, max_age_hours=0.0)
    assert policy.ready is False
    assert policy.is_stale(0.0) is False
    print("✓ StalenessPolicy: max_age_hours=0 -> not ready, nunca bloqueia por engano")

def test_recent_verification_not_stale():
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    assert policy.is_stale(time.time()) is False
    print("✓ StalenessPolicy: verificado agora -> não stale")

def test_old_verification_is_stale():
    policy = StalenessPolicy(enabled=True, max_age_hours=1.0)
    old = time.time() - 2 * 3600  # 2h atrás, limite é 1h
    assert policy.is_stale(old) is True
    print("✓ StalenessPolicy: verificado há mais que max_age_hours -> stale")


# ---------------------------------------------------------------------------
# Testes: LocationMemory — last_verified_at / mark_verified
# ---------------------------------------------------------------------------

def test_save_stamps_last_verified_at_equal_to_saved_at():
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0)
    loc = lm.get("mesa")
    assert loc["last_verified_at"] == loc["saved_at"]
    print("✓ LocationMemory: save() -> last_verified_at == saved_at")

def test_mark_verified_resets_clock_without_changing_position():
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0)
    _age_location(lm, "mesa", hours_ago=100.0)
    assert lm.mark_verified("mesa") is True
    loc = lm.get("mesa")
    assert loc["x"] == 1.0 and loc["y"] == 2.0  # posição intacta
    assert (time.time() - loc["last_verified_at"]) < 5  # relógio resetado
    print("✓ LocationMemory: mark_verified() reseta o relógio sem mexer na posição")

def test_mark_verified_unknown_location_returns_false():
    lm = _tmp_location_memory()
    assert lm.mark_verified("inexistente") is False
    print("✓ LocationMemory: mark_verified() em lugar inexistente -> False")

def test_resaving_location_also_resets_clock():
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0)
    _age_location(lm, "mesa", hours_ago=100.0)
    lm.save("mesa", x=1.5, y=2.5)  # reafirmar a posição também conta como confirmação
    loc = lm.get("mesa")
    assert (time.time() - loc["last_verified_at"]) < 5
    print("✓ LocationMemory: save() de novo no mesmo nome também reconfirma")


# ---------------------------------------------------------------------------
# Testes: SpotLocationTool — aviso de staleness, confirm_location, listagem
# ---------------------------------------------------------------------------

async def test_go_to_location_no_warning_when_disabled():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    _age_location(lm, "mesa", hours_ago=1000.0)  # bem velho, mas política desabilitada
    tool = SpotLocationTool(svc, location_memory=lm)  # staleness_policy default = disabled
    r = await tool.execute(action="go_to_location", name="mesa")
    assert "Aviso" not in r
    print("✓ go_to_location: política desabilitada -> nenhum aviso, mesmo em lugar muito velho")

async def test_go_to_location_warns_when_stale():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    _age_location(lm, "mesa", hours_ago=48.0)
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=policy)
    r = await tool.execute(action="go_to_location", name="mesa")
    assert "Cheguei" in r
    assert "Aviso" in r and "desatualizado" not in r  # a palavra usada no aviso é diferente da tag
    assert "verify_scene" in r and "confirm_location" in r
    print("✓ go_to_location: lugar stale -> aviso mecânico, aponta verify_scene + confirm_location")

async def test_go_to_location_no_warning_when_fresh():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=policy)
    r = await tool.execute(action="go_to_location", name="mesa")
    assert "Aviso" not in r
    print("✓ go_to_location: lugar recém-salvo -> sem aviso")

async def test_confirm_location_clears_future_staleness():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    _age_location(lm, "mesa", hours_ago=48.0)
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=policy)

    r1 = await tool.execute(action="go_to_location", name="mesa")
    assert "Aviso" in r1

    r_confirm = await tool.execute(action="confirm_location", name="mesa")
    assert "reconfirmado" in r_confirm

    r2 = await tool.execute(action="go_to_location", name="mesa")
    assert "Aviso" not in r2
    print("✓ confirm_location: reconfirmar remove o aviso na próxima navegação")

async def test_confirm_location_unknown_name():
    svc = MockSpotService()
    tool = SpotLocationTool(svc, location_memory=_tmp_location_memory())
    r = await tool.execute(action="confirm_location", name="inexistente")
    assert "não encontrado" in r
    print("✓ confirm_location: nome desconhecido -> mensagem clara")


# ---------------------------------------------------------------------------
# Testes: gap 4 (parte 2) — foto de referência e check_scene
# ---------------------------------------------------------------------------

async def test_save_current_as_captures_reference_image_when_available():
    svc = MockSpotService(camera_available=True)
    lm = _tmp_location_memory()
    tool = SpotLocationTool(svc, location_memory=lm)

    await tool.execute(action="save_current_as", name="mesa")
    assert lm.get("mesa")["reference_image_b64"] is not None
    print("✓ save_current_as: captura foto de referência quando a câmera está disponível")

async def test_save_current_as_no_image_when_camera_unavailable():
    svc = MockSpotService(camera_available=False)
    lm = _tmp_location_memory()
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="save_current_as", name="mesa")
    assert "salva" in r  # o save em si não falha por falta de câmera
    assert lm.get("mesa")["reference_image_b64"] is None
    print("✓ save_current_as: sem câmera -> salva mesmo assim, sem foto de referência")

async def test_confirm_location_updates_reference_image_when_available():
    svc = MockSpotService(camera_available=True)
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)  # sem imagem (save() direto, não via tool)
    tool = SpotLocationTool(svc, location_memory=lm)

    await tool.execute(action="confirm_location", name="mesa")
    assert lm.get("mesa")["reference_image_b64"] is not None
    print("✓ confirm_location: captura foto de referência quando a câmera está disponível")

async def test_confirm_location_keeps_old_image_when_camera_unavailable():
    svc = MockSpotService(camera_available=False)
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0, reference_image_b64="foto-antiga")
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="confirm_location", name="mesa")
    assert "câmera indisponível" in r
    assert lm.get("mesa")["reference_image_b64"] == "foto-antiga"  # preservada, não apagada
    print("✓ confirm_location: sem câmera agora -> mantém a foto antiga em vez de apagar")

async def test_check_scene_no_reference_yet():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)  # sem reference_image_b64
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="check_scene", name="mesa")
    assert isinstance(r, str)
    assert "não tem foto de referência" in r
    print("✓ check_scene: lugar sem foto de referência -> mensagem clara, não crasha")

async def test_check_scene_unknown_location():
    svc = MockSpotService()
    tool = SpotLocationTool(svc, location_memory=_tmp_location_memory())
    r = await tool.execute(action="check_scene", name="inexistente")
    assert "não encontrado" in r
    print("✓ check_scene: lugar desconhecido -> mensagem clara")

async def test_check_scene_returns_both_images_when_available():
    svc = MockSpotService(camera_available=True)
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0, reference_image_b64="foto-referencia")
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="check_scene", name="mesa")
    assert isinstance(r, list)
    assert r[0]["type"] == "text"
    urls = [b["image_url"]["url"] for b in r[1:]]
    assert any("foto-referencia" in u for u in urls)  # a referência salva
    assert len(urls) == 2  # referência + atual
    print("✓ check_scene: retorna as duas imagens (referência + atual) para o LLM comparar")

async def test_check_scene_current_camera_unavailable():
    svc = MockSpotService(camera_available=False)
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0, reference_image_b64="foto-referencia")
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="check_scene", name="mesa")
    assert isinstance(r, str)
    assert "Não foi possível capturar" in r
    print("✓ check_scene: câmera atual indisponível -> mensagem clara, não crasha")

async def test_list_locations_shows_stale_tag():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("fresca", x=0.0, y=0.0)
    lm.save("velha", x=1.0, y=1.0)
    _age_location(lm, "velha", hours_ago=48.0)
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=policy)

    r = await tool.execute(action="list_locations")
    fresca_line = next(l for l in r.splitlines() if "fresca" in l)
    velha_line = next(l for l in r.splitlines() if "velha" in l)
    assert "[desatualizado]" not in fresca_line
    assert "[desatualizado]" in velha_line
    print("✓ list_locations: indicador [desatualizado] só no lugar velho")

async def test_confirm_location_schema_present():
    svc = MockSpotService()
    tool = SpotLocationTool(svc, location_memory=_tmp_location_memory())
    schema = tool.to_schema()
    assert "confirm_location" in schema["function"]["parameters"]["properties"]["action"]["enum"]
    print("✓ spot_location: confirm_location presente no JSON Schema")


# ---------------------------------------------------------------------------
# Testes: factory
# ---------------------------------------------------------------------------

async def test_factory_wires_staleness_policy():
    from roboclaw.embodied.spot.skill_library import SkillLibrary
    from roboclaw.embodied.spot.tools import create_spot_tools

    svc = MockSpotService()
    tmp = tempfile.mkdtemp()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    _age_location(lm, "mesa", hours_ago=48.0)
    lib = SkillLibrary(pathlib.Path(tmp) / "skills.json")
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)

    tools = create_spot_tools(svc, location_memory=lm, skill_library=lib, staleness_policy=policy)
    location_tool = next(t for t in tools if t.name == "spot_location")
    r = await location_tool.execute(action="go_to_location", name="mesa")
    assert "Aviso" in r
    print("✓ factory: staleness_policy propagada corretamente até spot_location")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def main():
    print("=" * 62)
    print("Spot Location Staleness — testes isolados")
    print("=" * 62); print()

    sync_tests = [
        test_disabled_by_default_never_stale,
        test_enabled_ready_when_max_age_positive,
        test_zero_max_age_never_ready,
        test_recent_verification_not_stale,
        test_old_verification_is_stale,
        test_save_stamps_last_verified_at_equal_to_saved_at,
        test_mark_verified_resets_clock_without_changing_position,
        test_mark_verified_unknown_location_returns_false,
        test_resaving_location_also_resets_clock,
    ]
    async_tests = [
        test_go_to_location_no_warning_when_disabled,
        test_go_to_location_warns_when_stale,
        test_go_to_location_no_warning_when_fresh,
        test_confirm_location_clears_future_staleness,
        test_confirm_location_unknown_name,
        test_save_current_as_captures_reference_image_when_available,
        test_save_current_as_no_image_when_camera_unavailable,
        test_confirm_location_updates_reference_image_when_available,
        test_confirm_location_keeps_old_image_when_camera_unavailable,
        test_check_scene_no_reference_yet,
        test_check_scene_unknown_location,
        test_check_scene_returns_both_images_when_available,
        test_check_scene_current_camera_unavailable,
        test_list_locations_shows_stale_tag,
        test_confirm_location_schema_present,
        test_factory_wires_staleness_policy,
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
