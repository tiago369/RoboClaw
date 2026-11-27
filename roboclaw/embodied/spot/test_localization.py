"""
test_localization.py — testes isolados sem ROS2, sem hardware.
cd RoboClaw && python roboclaw/embodied/spot/test_localization.py

Cobre:
  1. scan_adherence/occupied_mask — a conta da aderência do laser ao mapa.
  2. Bloqueio de movimento com localização degradada (move_*/rotate/navigate).
  3. Relocalizer — escalonamento auto (local → global) e erro com números.
  4. SpotLocalizationTool — formatação e from_location.
  5. SpotTool._navigate — falha de localização/geofence não é repetida;
     nav_attempts/attempt_errors no episódio; spot.navigation.max_attempts.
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

import numpy as np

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

sys.modules["roboclaw.agent.tools.base"].Tool = _Tool

from roboclaw.embodied.spot.failures import FailureCategory
from roboclaw.embodied.spot.localization_monitor import occupied_mask, scan_adherence
from roboclaw.embodied.spot.location_memory import LocationMemory
from roboclaw.embodied.spot.relocalizer import Relocalizer
from roboclaw.embodied.spot.service import SpotService
from roboclaw.embodied.spot.tools import SpotLocalizationTool, SpotLocationTool


def _status(pct: float | None, verdict: str | None = None) -> dict:
    verdict = verdict or ("ok" if pct is not None and pct >= 60 else "degraded")
    return {"verdict": verdict, "adherence_pct": pct, "n_scans": 5 if pct is not None else 0,
            "pose": {"x": 1.0, "y": 2.0, "yaw_deg": 30.0},
            "amcl_std": {"x_m": 0.05, "y_m": 0.05, "yaw_deg": 3.0},
            "reason": "" if verdict == "ok" else f"aderência do laser ao mapa {pct}% < 60%"}


def _fixed(status: dict):
    async def _f() -> dict:
        return status
    return _f


# ---------------------------------------------------------------------------
# 1. Aderência
# ---------------------------------------------------------------------------

def _wall_map() -> tuple[np.ndarray, float]:
    """Mapa 10 m x 10 m (0,05 m/célula, origem 0,0) com uma parede em x = 5 m."""
    res = 0.05
    grid = np.zeros((200, 200), dtype=np.int16)
    grid[:, 100] = 100
    return occupied_mask(grid), res

def _scan_at_wall_from(x: float, y: float) -> np.ndarray:
    """Alcances de um laser em (x, y, yaw=0) que enxerga a parede em x = 5 m."""
    a = np.linspace(-0.5, 0.5, 60)
    return (5.0 - x) / np.cos(a), a

def test_adherence_high_with_correct_pose():
    occ, res = _wall_map()
    ranges, a = _scan_at_wall_from(2.0, 5.0)
    fit = scan_adherence(ranges, a[0], a[1] - a[0], 0.1, 30.0, (2.0, 5.0, 0.0), occ, (0.0, 0.0), res)
    assert fit > 0.95, fit
    print(f"✓ aderência: pose certa -> {100 * fit:.0f}%")

def test_adherence_low_with_wrong_pose():
    occ, res = _wall_map()
    ranges, a = _scan_at_wall_from(2.0, 5.0)
    # robô acha que está 1 m à frente e girado 25°
    fit = scan_adherence(ranges, a[0], a[1] - a[0], 0.1, 30.0,
                         (3.0, 5.0, math.radians(25)), occ, (0.0, 0.0), res)
    assert fit < 0.3, fit
    print(f"✓ aderência: pose errada (1 m, 25°) -> {100 * fit:.0f}%")

def test_adherence_none_without_enough_points():
    occ, res = _wall_map()
    ranges = np.full(60, np.inf)
    assert scan_adherence(ranges, -0.5, 0.017, 0.1, 30.0, (2.0, 5.0, 0.0), occ, (0.0, 0.0), res) is None
    print("✓ aderência: scan sem pontos válidos -> None (sem medição, não 0%)")

def test_occupied_mask_dilates_two_cells():
    grid = np.zeros((9, 9), dtype=np.int16)
    grid[4, 4] = 100
    occ = occupied_mask(grid)
    assert occ[4, 6] and occ[4, 2] and not occ[4, 7]
    print("✓ occupied_mask: dilata 2 células (~0,10 m)")


# ---------------------------------------------------------------------------
# 2. Bloqueio de movimento
# ---------------------------------------------------------------------------

def _service(status: dict) -> SpotService:
    svc = SpotService()
    svc._ready = True
    svc._localization.status = _fixed(status)
    return svc

async def test_move_refused_when_degraded():
    svc = _service(_status(19.0))
    for coro in (svc.move_forward(1.0), svc.move_left(0.5), svc.rotate(90.0)):
        data = json.loads(await coro)
        assert data["status"] == "error"
        assert data["failure_category"] == FailureCategory.LOCALIZATION
        assert "19" in data["error"]
    print("✓ move_*/rotate: localização degradada -> movimento recusado com a aderência")

async def test_navigate_refused_before_leaving_when_degraded():
    svc = _service(_status(19.0))
    data = json.loads(await svc.navigate_to_pose(1.0, 1.0))
    assert data["failure_category"] == FailureCategory.LOCALIZATION
    assert data["adherence_pct"] == 19.0
    print("✓ navigate_to_pose: localização degradada -> recusa antes de sair")

async def test_navigate_refused_when_localization_unavailable():
    svc = _service({**_status(None, "degraded"), "reason": "/map não recebido em 5s"})
    data = json.loads(await svc.navigate_to_pose(1.0, 1.0))
    assert data["failure_category"] == FailureCategory.LOCALIZATION
    assert "/map" in data["error"]
    print("✓ navigate_to_pose: sem /map -> recusa (não navega sem medir)")


# ---------------------------------------------------------------------------
# 3. Relocalizer
# ---------------------------------------------------------------------------

class _SeqMonitor:
    def __init__(self, pcts: list[float], adherence_ok: float = 0.60):
        self._pcts = list(pcts)
        self.adherence_ok = adherence_ok
    async def status(self) -> dict:
        return _status(self._pcts.pop(0))

def _relocalizer(pcts: list[float], adherence_ok: float = 0.60) -> tuple[Relocalizer, list[str]]:
    calls: list[str] = []
    r = Relocalizer(service=None, monitor=_SeqMonitor(pcts, adherence_ok))
    async def _noop(): pass
    async def _local(): calls.append("local")
    async def _global(): calls.append("global")
    async def _stage(*args): calls.append(f"stage{args}")
    r._ensure_ros, r._local, r._global, r._stage = _noop, _local, _global, _stage
    return r, calls

async def test_auto_stops_after_local_if_enough():
    r, calls = _relocalizer([82.0])
    res = await r.relocalize("auto")
    assert res["status"] == "ok" and calls == ["local"]
    print("✓ relocalize auto: local chega a 82% -> não faz o global")

async def test_auto_escalates_to_global():
    r, calls = _relocalizer([55.0, 86.0])
    res = await r.relocalize("auto")
    assert res["status"] == "ok" and calls == ["local", "global"]
    assert [a["adherence_pct"] for a in res["attempts"]] == [55.0, 86.0]
    print("✓ relocalize auto: local 55% -> global 86% -> ok")

async def test_relocalize_fails_below_60_with_numbers():
    r, _ = _relocalizer([45.0, 52.0])
    res = await r.relocalize("auto")
    assert res["status"] == "error"
    assert "local: 45%" in res["error"] and "global: 52%" in res["error"]
    print("✓ relocalize: 45%/52% (< 60%) -> erro com os números de cada método")

async def test_relocalize_success_uses_movement_threshold():
    """Hallway (2026-09-25): bem localizado com ~66%. O sucesso usa o mesmo
    critério que libera o movimento (≥ 60%), não um limite mais alto."""
    r, calls = _relocalizer([67.0])
    res = await r.relocalize("auto")
    assert res["status"] == "ok" and calls == ["local"]
    print("✓ relocalize: 67% (lugar bem localizado com pouca estrutura) -> ok")

async def test_relocalize_error_uses_monitor_threshold():
    r, _ = _relocalizer([25.0], adherence_ok=0.30)
    res = await r.relocalize("local")
    assert res["status"] == "error" and "chegou a 30%" in res["error"], res["error"]
    print("✓ relocalize: a mensagem de erro cita o limite configurado do monitor (30%)")

async def _monitor_verdict(adherence_ok: float | None, fit: float) -> dict:
    """LocalizationMonitor.status() de verdade, com mapa/scans falsos: cada scan
    rende `fit` de aderência."""
    from roboclaw.embodied.spot.localization_monitor import LocalizationMonitor
    svc = SpotService() if adherence_ok is None else SpotService(adherence_ok=adherence_ok)
    svc._ready = True
    async def _pose(): return None
    svc.get_current_pose = _pose
    mon: LocalizationMonitor = svc._localization
    mon._subscribed = True
    mon._occ, mon._map_info = np.zeros((2, 2), dtype=bool), object()
    mon._adherence = lambda scan, occ, info: fit
    task = asyncio.create_task(mon.status())
    await asyncio.sleep(0.05)
    for _ in range(5):
        mon._scan_cb(object())
    return await task

async def test_monitor_threshold_configurable():
    default = await _monitor_verdict(None, 0.40)
    assert default["verdict"] == "degraded" and "< 60%" in default["reason"]
    lowered = await _monitor_verdict(0.30, 0.40)
    assert lowered["verdict"] == "ok" and lowered["adherence_pct"] == 40.0
    still_low = await _monitor_verdict(0.30, 0.20)
    assert still_low["verdict"] == "degraded" and "< 30%" in still_low["reason"]
    print("✓ LocalizationMonitor: 40% é degraded com o default (60%) e ok com 30%; 20% segue degraded")

def test_manifest_adherence_ok():
    from roboclaw.embodied.spot.ros_link import manifest
    tmp = pathlib.Path(tempfile.mkdtemp())
    old = os.environ.get("ROBOCLAW_HOME")
    os.environ["ROBOCLAW_HOME"] = str(tmp)
    try:
        for block, expected in (({}, 0.60), ({"localization": {"adherence_ok_pct": 30}}, 0.30)):
            (tmp / "spot_manifest.json").write_text(json.dumps({"robot_type": "spot", "spot": block}))
            assert abs(manifest.load_adherence_ok() - expected) < 1e-9, block
    finally:
        if old is None:
            os.environ.pop("ROBOCLAW_HOME", None)
        else:
            os.environ["ROBOCLAW_HOME"] = old
    print("✓ spot.localization.adherence_ok_pct: default 60%, 30 -> 0.30")

async def test_from_pose_requires_coordinates():
    r, _ = _relocalizer([])
    try:
        await r.relocalize("from_pose", x=1.0)
    except ValueError:
        print("✓ relocalize from_pose sem x/y/yaw -> ValueError")
        return
    raise AssertionError("esperava ValueError")


# ---------------------------------------------------------------------------
# 4. SpotLocalizationTool
# ---------------------------------------------------------------------------

class _MockSvc:
    def __init__(self, status: dict, reloc: dict | None = None):
        self._status, self._reloc = status, reloc
        self.reloc_calls: list[dict] = []
    async def localization_status(self) -> dict:
        return self._status
    async def relocalize(self, **kwargs) -> dict:
        self.reloc_calls.append(kwargs)
        return self._reloc

def _lm() -> LocationMemory:
    return LocationMemory(pathlib.Path(tempfile.mkdtemp()) / "locs.json")

async def test_tool_status_degraded_says_motion_blocked():
    tool = SpotLocalizationTool(_MockSvc(_status(19.0)), location_memory=_lm())
    r = await tool.execute(action="localization_status")
    assert "degradada" in r and "19" in r and "relocalize" in r
    print("✓ spot_localization: status degradado -> mostra aderência e manda relocalizar")

async def test_tool_relocalize_failure_tells_agent_to_stop():
    reloc = {"status": "error", "attempts": [{"method": "local", "adherence_pct": 40.0},
                                             {"method": "global", "adherence_pct": 52.0}],
             "localization": _status(52.0),
             "error": "Relocalização falhou — aderência do laser ao mapa não chegou a 60% (local: 40%, global: 52%)"}
    tool = SpotLocalizationTool(_MockSvc(_status(19.0), reloc), location_memory=_lm())
    r = await tool.execute(action="relocalize")
    assert "Relocalização falhou" in r and "local: 40%" in r and "global: 52%" in r
    assert "Pare e informe" in r
    print("✓ spot_localization: relocalize falhou -> números de cada método + parar")

async def test_tool_from_location_uses_saved_pose():
    lm = _lm()
    lm.save("doca", x=3.6, y=-3.2, yaw_deg=-69.0)
    reloc = {"status": "ok", "attempts": [{"method": "from_pose", "adherence_pct": 84.0}],
             "localization": _status(84.0)}
    svc = _MockSvc(_status(19.0), reloc)
    tool = SpotLocalizationTool(svc, location_memory=lm)
    r = await tool.execute(action="relocalize", method="from_location", name="doca")
    assert svc.reloc_calls == [{"method": "from_pose", "x": 3.6, "y": -3.2, "yaw_deg": -69.0}]
    assert "Relocalizado" in r
    print("✓ spot_localization: from_location -> relocalize na pose salva do lugar")


# ---------------------------------------------------------------------------
# 5. Sem retry automático em falha de localização
# ---------------------------------------------------------------------------

class _NavSvc:
    def __init__(self):
        self.calls = 0
        self.pending_scene_verification = None
        self.object_not_found = None
    async def get_current_pose(self):
        return {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
    async def navigate_to_pose(self, **kwargs) -> str:
        self.calls += 1
        return json.dumps({"status": "error", "failure_category": FailureCategory.LOCALIZATION,
                           "error": "Localização degradada ao chegar (aderência 19% < 60%)"})

async def test_localization_failure_not_retried():
    svc = _NavSvc()
    lm = _lm()
    lm.save("mesa", x=1.0, y=1.0)
    tool = SpotLocationTool(svc, location_memory=lm)
    r = await tool.execute(action="go_to_location", name="mesa")
    assert svc.calls == 1
    assert "Localização degradada" in r
    print("✓ go_to_location: localização degradada -> sem segunda tentativa, erro exato")

class _Mem:
    def __init__(self):
        self.stored: list[dict] = []
    def retrieve(self, *args, **kwargs):
        return ""
    def store(self, subtask, outcome, env_state, kind="task"):
        self.stored.append({"subtask": subtask, "outcome": outcome, "env_state": env_state})

async def test_go_to_location_failure_stored_as_episode():
    mem = _Mem()
    lm = _lm()
    lm.save("mesa", x=1.0, y=1.0)
    tool = SpotLocationTool(_NavSvc(), location_memory=lm, episode_memory=mem)
    await tool.execute(action="go_to_location", name="mesa")
    assert [(e["subtask"], e["outcome"]) for e in mem.stored] == [("go_to_location", "failed")]
    assert mem.stored[0]["env_state"]["location_name"] == "mesa"
    assert mem.stored[0]["env_state"]["nav_attempts"] == 1
    print("✓ go_to_location: navegação recusada -> episódio failed gravado")

class _AbortThenOkSvc(_NavSvc):
    async def navigate_to_pose(self, **kwargs) -> str:
        self.calls += 1
        if self.calls == 1:
            return json.dumps({"status": "error", "error": "Nav2 ABORTED"})
        return json.dumps({"status": "ok", "target": {"x": 1.0, "y": 1.0}})

async def test_internal_retry_success_reports_first_failure():
    mem = _Mem()
    lm = _lm()
    lm.save("mesa", x=1.0, y=1.0)
    tool = SpotLocationTool(_AbortThenOkSvc(), location_memory=lm, episode_memory=mem)
    r = await tool.execute(action="go_to_location", name="mesa")
    text = r if isinstance(r, str) else r[0]["text"]
    assert "tentativa 2" in text and "Nav2 ABORTED" in text
    env = mem.stored[0]["env_state"]
    assert mem.stored[0]["outcome"] == "success"
    assert env["nav_attempts"] == 2 and env["attempt_errors"] == ["tentativa 1: Nav2 ABORTED"]
    print("✓ go_to_location: sucesso no retry interno -> 1ª falha no episódio e na resposta")

class _SeqNavSvc(_NavSvc):
    """navigate_to_pose devolve as respostas dadas, em ordem (a última se repete)."""
    def __init__(self, *responses: dict):
        super().__init__()
        self._responses = list(responses)
    async def navigate_to_pose(self, **kwargs) -> str:
        self.calls += 1
        return json.dumps(self._responses[min(self.calls, len(self._responses)) - 1])

_OK = {"status": "ok", "target": {"x": 1.0, "y": 1.0}}
_ABORTED = {"status": "error", "error": "Nav2 ABORTED"}

def _location_tool(svc, mem=None) -> SpotLocationTool:
    lm = _lm()
    lm.save("mesa", x=1.0, y=1.0)
    return SpotLocationTool(svc, location_memory=lm, episode_memory=mem)

async def test_first_try_success_reports_one_attempt():
    mem = _Mem()
    svc = _SeqNavSvc(_OK)
    await _location_tool(svc, mem).execute(action="go_to_location", name="mesa")
    env = mem.stored[0]["env_state"]
    assert svc.calls == 1 and mem.stored[0]["outcome"] == "success"
    assert env["nav_attempts"] == 1 and env["attempt_errors"] == []
    assert env["location_name"] == "mesa"
    print("✓ _navigate: sucesso de primeira -> nav_attempts=1, attempt_errors=[]")

async def test_all_attempts_failed_stored_with_each_error():
    mem = _Mem()
    svc = _SeqNavSvc(_ABORTED, {"status": "error", "error": "timeout"})
    r = await _location_tool(svc, mem).execute(action="go_to_location", name="mesa")
    env = mem.stored[0]["env_state"]
    assert svc.calls == 2 and mem.stored[0]["outcome"] == "failed"
    assert env["location_name"] == "mesa" and env["nav_attempts"] == 2
    assert env["attempt_errors"] == ["tentativa 1: Nav2 ABORTED", "tentativa 2: timeout"]
    assert env["error"] == "tentativa 1: Nav2 ABORTED; tentativa 2: timeout"
    assert "tentativa 1: Nav2 ABORTED; tentativa 2: timeout" in r
    print("✓ go_to_location: todas as tentativas falham -> episódio failed com cada erro")

async def test_max_attempts_one_disables_retry():
    mem = _Mem()
    svc = _SeqNavSvc(_ABORTED, _OK)
    tool = _location_tool(svc, mem)
    tool._nav_max_attempts = 1
    r = await tool.execute(action="go_to_location", name="mesa")
    env = mem.stored[0]["env_state"]
    assert svc.calls == 1 and mem.stored[0]["outcome"] == "failed"
    assert env["nav_attempts"] == 1 and env["attempt_errors"] == ["tentativa 1: Nav2 ABORTED"]
    assert env["error"] == "tentativa 1: Nav2 ABORTED" and "Nav2 ABORTED" in r
    print("✓ _navigate: max_attempts=1 -> sem retry interno")

async def test_out_of_bounds_not_retried():
    mem = _Mem()
    svc = _SeqNavSvc({"status": "error", "failure_category": FailureCategory.OUT_OF_BOUNDS,
                      "error": "Destino fora do geofence"}, _OK)
    await _location_tool(svc, mem).execute(action="go_to_location", name="mesa")
    env = mem.stored[0]["env_state"]
    assert svc.calls == 1 and mem.stored[0]["outcome"] == "failed"
    assert env["nav_attempts"] == 1 and env["attempt_errors"] == []
    assert env["error"] == "Destino fora do geofence"
    print("✓ _navigate: OUT_OF_BOUNDS -> sem retry, nav_attempts=1")

async def test_unknown_location_stores_nothing():
    mem = _Mem()
    svc = _SeqNavSvc(_OK)
    r = await _location_tool(svc, mem).execute(action="go_to_location", name="cozinha")
    assert "não encontrado" in r and svc.calls == 0 and mem.stored == []
    print("✓ go_to_location: lugar desconhecido -> nenhum episódio (não é navegação)")

async def test_factory_applies_nav_max_attempts():
    from roboclaw.embodied.spot.arm_pose_memory import ArmPoseMemory
    from roboclaw.embodied.spot.skill_library import SkillLibrary
    from roboclaw.embodied.spot.tools import create_spot_tools
    tmp = pathlib.Path(tempfile.mkdtemp())
    svc = _SeqNavSvc(_ABORTED, _OK)
    lm = _lm()
    lm.save("mesa", x=1.0, y=1.0)
    tools = create_spot_tools(svc, location_memory=lm, nav_max_attempts=1,
                              skill_library=SkillLibrary(tmp / "skills.json"),
                              arm_pose_memory=ArmPoseMemory(tmp / "poses.json"))
    assert all(t._nav_max_attempts == 1 for t in tools)
    base = next(t for t in tools if t.name == "spot_base")
    r = await base.execute(action="navigate_to_pose", x=1.0, y=1.0)
    assert svc.calls == 1 and "Nav2 ABORTED" in r
    default = create_spot_tools(svc, location_memory=lm,
                                skill_library=SkillLibrary(tmp / "skills.json"),
                                arm_pose_memory=ArmPoseMemory(tmp / "poses.json"))
    assert all(t._nav_max_attempts == 2 for t in default)
    print("✓ create_spot_tools: nav_max_attempts chega a todos os tools (default 2)")

def test_manifest_nav_max_attempts():
    from roboclaw.embodied.embodiment.manifest.spot_loader import load_nav_max_attempts
    tmp = pathlib.Path(tempfile.mkdtemp())
    for block, expected in (({}, 2), ({"navigation": {"max_attempts": 1}}, 1),
                            ({"navigation": {"max_attempts": 0}}, 1)):
        path = tmp / "spot_manifest.json"
        path.write_text(json.dumps({"robot_type": "spot", "spot": block}))
        assert load_nav_max_attempts(path) == expected, block
    bundled = pathlib.Path(_ROOT) / "roboclaw/embodied/embodiment/manifest/spot_manifest.json"
    assert load_nav_max_attempts(bundled) == 2
    print("✓ spot.navigation.max_attempts: default 2, 1 desliga o retry")


async def main() -> int:
    print("=" * 62)
    print("Spot Localization — testes isolados")
    print("=" * 62)
    sync_tests = [
        test_adherence_high_with_correct_pose,
        test_adherence_low_with_wrong_pose,
        test_adherence_none_without_enough_points,
        test_occupied_mask_dilates_two_cells,
        test_manifest_nav_max_attempts,
        test_manifest_adherence_ok,
    ]
    async_tests = [
        test_move_refused_when_degraded,
        test_navigate_refused_before_leaving_when_degraded,
        test_navigate_refused_when_localization_unavailable,
        test_auto_stops_after_local_if_enough,
        test_auto_escalates_to_global,
        test_relocalize_fails_below_60_with_numbers,
        test_relocalize_success_uses_movement_threshold,
        test_relocalize_error_uses_monitor_threshold,
        test_monitor_threshold_configurable,
        test_from_pose_requires_coordinates,
        test_tool_status_degraded_says_motion_blocked,
        test_tool_relocalize_failure_tells_agent_to_stop,
        test_tool_from_location_uses_saved_pose,
        test_localization_failure_not_retried,
        test_go_to_location_failure_stored_as_episode,
        test_internal_retry_success_reports_first_failure,
        test_first_try_success_reports_one_attempt,
        test_all_attempts_failed_stored_with_each_error,
        test_max_attempts_one_disables_retry,
        test_out_of_bounds_not_retried,
        test_unknown_location_stores_nothing,
        test_factory_applies_nav_max_attempts,
    ]
    failed = 0
    for t in sync_tests + async_tests:
        try:
            result = t()
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            import traceback
            print(f"✗ {t.__name__}: FAILED")
            traceback.print_exc()
            failed += 1
    total = len(sync_tests) + len(async_tests)
    print()
    print(f"{failed}/{total} FALHARAM." if failed else f"Todos os {total} testes passaram.")
    return failed


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
