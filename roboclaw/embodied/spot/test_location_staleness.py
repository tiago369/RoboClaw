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
        self.pending_scene_verification: str | None = None
        self.pending_grasp_verification: str | None = None
        self.object_not_found: str | None = None
        self.failed_grasp: str | None = None

    def _ensure_ready(self): pass

    def get_camera_jpeg_b64(self, quality: int = 80) -> str | None:
        return "ZmFrZS1qcGVn" if self._camera_available else None  # base64("fake-jpeg")

    async def get_current_pose(self) -> dict | None:
        return {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}

    async def navigate_to_pose(self, x, y, yaw_deg=0.0, frame_id="map", timeout_s=60.0) -> str:
        self.calls.append("navigate_to_pose")
        return json.dumps({"status": "ok", "action": "navigate_to_pose",
                           "target": {"x": x, "y": y, "yaw_deg": yaw_deg}})

    async def move_to_home(self, timeout_s: float = 35.0) -> str:
        self.calls.append("move_to_home")
        return json.dumps({"status": "ok", "action": "move_to_home"})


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

async def test_go_to_location_empty_gripper_brings_arm_home():
    """S7 hand-off: arriving with nothing in the gripper, the arm goes home after the navigation."""
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=StalenessPolicy(enabled=False))
    r = await tool.execute(action="go_to_location", name="mesa")
    text = r if isinstance(r, str) else r[0]["text"]
    assert svc.calls == ["navigate_to_pose", "move_to_home"], svc.calls
    assert "Braço levado à home" in text, text
    print("✓ go_to_location: garra vazia -> braço à home ao chegar")

async def test_go_to_location_holding_leaves_arm_in_carry():
    """S7 hand-off: carrying an object, arrival does not move the arm (an extra move can drop it)."""
    svc = MockSpotService()
    svc.holding_object = True
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=StalenessPolicy(enabled=False))
    r = await tool.execute(action="go_to_location", name="mesa")
    text = r if isinstance(r, str) else r[0]["text"]
    assert svc.calls == ["navigate_to_pose"], svc.calls
    assert "Braço levado à home" not in text, text
    print("✓ go_to_location: segurando objeto -> braço fica em carry")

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

async def test_go_to_location_stale_sets_pending_scene_verification():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    _age_location(lm, "mesa", hours_ago=48.0)
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=policy)

    await tool.execute(action="go_to_location", name="mesa")
    assert svc.pending_scene_verification == "mesa"
    print("✓ go_to_location: lugar stale -> seta pending_scene_verification no SpotService")

async def test_go_to_location_fresh_leaves_pending_scene_verification_unset():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=policy)

    await tool.execute(action="go_to_location", name="mesa")
    assert svc.pending_scene_verification is None
    print("✓ go_to_location: lugar recém-salvo -> não seta pending_scene_verification")

async def test_confirm_location_clears_pending_scene_verification():
    svc = MockSpotService()
    svc.pending_scene_verification = "mesa"
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0)
    tool = SpotLocationTool(svc, location_memory=lm)

    await tool.execute(action="confirm_location", name="mesa")
    assert svc.pending_scene_verification is None
    print("✓ confirm_location: limpa pending_scene_verification no SpotService")

async def test_check_scene_success_clears_pending_scene_verification():
    svc = MockSpotService(camera_available=True)
    svc.pending_scene_verification = "mesa"
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0, reference_image_b64="foto-referencia")
    tool = SpotLocationTool(svc, location_memory=lm)

    await tool.execute(action="check_scene", name="mesa")
    assert svc.pending_scene_verification is None
    print("✓ check_scene: sucesso limpa pending_scene_verification no SpotService")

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

async def test_confirm_location_never_overwrites_existing_reference():
    """S4 rodada 2 (trials 20/22/32/42): o agente reconfirmou cenas alteradas;
    se confirm_location trocasse a foto, a cena alterada virava a referência."""
    svc = MockSpotService(camera_available=True)
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=1.0, reference_image_b64="foto-antiga")
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="confirm_location", name="mesa")
    assert "reconfirmado" in r
    assert lm.get("mesa")["reference_image_b64"] == "foto-antiga"
    print("✓ confirm_location: nunca troca uma foto de referência existente")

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

# ---------------------------------------------------------------------------
# Testes: comparação automática ao chegar, gate de distância, navegação
# ---------------------------------------------------------------------------

class _ScriptedNavService(MockSpotService):
    """navigate_to_pose devolve as respostas da lista em ordem e registra o timeout."""
    def __init__(self, responses: list[dict], pose: dict | None = None):
        super().__init__()
        self._responses = list(responses)
        self._pose = pose if pose is not None else {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}
        self.timeouts: list[float] = []

    async def get_current_pose(self) -> dict | None:
        return self._pose

    async def navigate_to_pose(self, x, y, yaw_deg=0.0, frame_id="map", timeout_s=60.0) -> str:
        self.calls.append("navigate_to_pose")
        self.timeouts.append(timeout_s)
        return json.dumps(self._responses.pop(0))

_NAV_OK = {"status": "ok", "action": "navigate_to_pose", "target": {}}
_NAV_TIMEOUT = {"status": "error", "failure_category": "timeout",
                "error": "Navegação não terminou em 60s — goal cancelado"}
_NAV_ABORTED = {"status": "error", "failure_category": "planning",
                "error": "Nav2 não chegou ao alvo (status ABORTED)"}

async def test_check_scene_refused_when_far_from_location():
    svc = MockSpotService(camera_available=True)  # pose (1, 2)
    svc.pending_scene_verification = "doca"
    lm = _tmp_location_memory()
    lm.save("doca", x=4.0, y=-3.0, reference_image_b64="foto-referencia")
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="check_scene", name="doca")
    assert isinstance(r, str) and "recusada" in r
    assert svc.pending_scene_verification == "doca"  # recusa não conta como verificação
    print("✓ check_scene: robô a mais de 1 m do lugar -> comparação recusada")

async def test_go_to_location_with_reference_returns_comparison():
    svc = MockSpotService(camera_available=True)
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0, reference_image_b64="foto-referencia")
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="go_to_location", name="mesa")
    assert isinstance(r, list)
    assert "Cheguei" in r[0]["text"]
    assert sum(1 for part in r if part["type"] == "image_url") == 2
    print("✓ go_to_location: lugar com foto de referência -> compara automaticamente ao chegar")

async def test_go_to_location_stale_without_reference_points_to_valid_call():
    svc = MockSpotService()
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0)
    _age_location(lm, "mesa", hours_ago=48.0)
    policy = StalenessPolicy(enabled=True, max_age_hours=24.0)
    tool = SpotLocationTool(svc, location_memory=lm, staleness_policy=policy)

    r = await tool.execute(action="go_to_location", name="mesa")
    assert "spot_perception(action='verify_scene')" in r
    print("✓ go_to_location: aviso sem foto aponta para spot_perception(action='verify_scene')")

async def test_navigation_retries_once_after_failure():
    svc = _ScriptedNavService([_NAV_TIMEOUT, _NAV_OK])
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0)
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="go_to_location", name="mesa")
    assert "Cheguei" in r
    assert svc.calls.count("navigate_to_pose") == 2
    print("✓ navegação: primeira tentativa falha -> segunda tentativa automática")

async def test_navigation_both_attempts_fail_reports_exact_errors():
    svc = _ScriptedNavService([_NAV_TIMEOUT, _NAV_ABORTED])
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0)
    tool = SpotLocationTool(svc, location_memory=lm)

    r = await tool.execute(action="go_to_location", name="mesa")
    assert "Navegação não terminou em 60s" in r
    assert "status ABORTED" in r
    print("✓ navegação: duas falhas -> erro com a mensagem exata de cada tentativa")

async def test_navigation_geofence_block_not_retried():
    blocked = {"status": "error", "failure_category": "out_of_bounds", "error": "geofence"}
    svc = _ScriptedNavService([blocked])
    lm = _tmp_location_memory()
    lm.save("mesa", x=1.0, y=2.0)
    tool = SpotLocationTool(svc, location_memory=lm)

    await tool.execute(action="go_to_location", name="mesa")
    assert svc.calls.count("navigate_to_pose") == 1
    print("✓ navegação: bloqueio do geofence não é repetido")

async def test_navigation_timeout_scales_with_distance():
    svc = _ScriptedNavService([_NAV_OK, _NAV_OK], pose={"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
    lm = _tmp_location_memory()
    lm.save("perto", x=0.5, y=0.0)
    lm.save("longe", x=6.8, y=0.0)
    tool = SpotLocationTool(svc, location_memory=lm)

    await tool.execute(action="go_to_location", name="perto")
    await tool.execute(action="go_to_location", name="longe")
    assert svc.timeouts[0] < svc.timeouts[1]
    assert svc.timeouts[1] > 60.0
    print("✓ navegação: timeout do Nav2 cresce com a distância até o alvo")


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
        test_go_to_location_empty_gripper_brings_arm_home,
        test_go_to_location_holding_leaves_arm_in_carry,
        test_go_to_location_no_warning_when_disabled,
        test_go_to_location_warns_when_stale,
        test_go_to_location_no_warning_when_fresh,
        test_go_to_location_stale_sets_pending_scene_verification,
        test_go_to_location_fresh_leaves_pending_scene_verification_unset,
        test_confirm_location_clears_future_staleness,
        test_confirm_location_clears_pending_scene_verification,
        test_check_scene_success_clears_pending_scene_verification,
        test_confirm_location_unknown_name,
        test_save_current_as_captures_reference_image_when_available,
        test_save_current_as_no_image_when_camera_unavailable,
        test_confirm_location_updates_reference_image_when_available,
        test_confirm_location_never_overwrites_existing_reference,
        test_check_scene_no_reference_yet,
        test_check_scene_unknown_location,
        test_check_scene_returns_both_images_when_available,
        test_check_scene_current_camera_unavailable,
        test_list_locations_shows_stale_tag,
        test_confirm_location_schema_present,
        test_factory_wires_staleness_policy,
        test_check_scene_refused_when_far_from_location,
        test_go_to_location_with_reference_returns_comparison,
        test_go_to_location_stale_without_reference_points_to_valid_call,
        test_navigation_retries_once_after_failure,
        test_navigation_both_attempts_fail_reports_exact_errors,
        test_navigation_geofence_block_not_retried,
        test_navigation_timeout_scales_with_distance,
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
