"""
test_surface_place.py — SurfacePlacer (place_on_surface) sem robô.

Pontos sintéticos das câmeras frontais no frame body: chão em z=-0.51, mesa com tampo em z=-0.07 a partir de
x = edge_x; mão na home (0.70, 0, 0.50). Roda onde rclpy/scipy existem (container roboclaw-ros-bridge):
    python3 test_surface_place.py
"""
from __future__ import annotations

import asyncio
import json
import types

import numpy as np

from roboclaw.embodied.spot import surface_place
from roboclaw.embodied.spot.surface_place import SurfacePlacer, find_surface

FLOOR, TABLE = -0.51, -0.07
HAND = (0.70, 0.0, 0.50)


def _cloud(edge_x=0.82, table=True, box=None, arm=True, face=True, top=True) -> np.ndarray:
    """Grade de pontos no corredor: chão antes da borda, tampo da mesa depois; box=(x0,x1,y0,y1,top)."""
    x, y = np.meshgrid(np.arange(0.30, 1.60, 0.01), np.arange(-0.30, 0.30, 0.01))
    x, y = x.ravel(), y.ravel()
    z = np.where(table & (x >= edge_x), TABLE, FLOOR)
    if table and face:  # face da frente da mesa (o que as câmeras frontais mais veem)
        fy, fz = np.meshgrid(np.arange(-0.30, 0.30, 0.01), np.arange(FLOOR + 0.05, TABLE, 0.01))
        x = np.concatenate([x, np.full(fy.size, edge_x)])
        y, z = np.concatenate([y, fy.ravel()]), np.concatenate([z, fz.ravel()])
    if table and not top:  # tampo invisível (câmeras na altura dele): tira os pontos do tampo
        keep = ~((x > edge_x) & (z == TABLE))
        x, y, z = x[keep], y[keep], z[keep]
    if box is not None:
        x0, x1, y0, y1, top = box
        z = np.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1), top, z)
    pts = np.column_stack([x, y, z])
    if arm:  # o braço e o objeto segurado também aparecem na vista
        a = np.column_stack([np.full(200, 0.70), np.linspace(-0.03, 0.03, 200), np.linspace(0.38, 0.50, 200)])
        pts = np.vstack([pts, a])
    return pts


class _Svc:
    """Braço fake: a mão anda o que é comandado; a mesa segura o objeto (mão - hang) e a força sobe no contato."""

    def __init__(self, holding=True, hang=0.06, true_hang=None, home_ok=True, pitch=88.8):
        self._held_hang_m = hang
        self.true_hang = hang if true_hang is None else true_hang
        self.hand = list(HAND)
        self.home_ok, self.pitch = home_ok, pitch
        self.calls: list = []
        self._gripper_state = types.SimpleNamespace(holding_check=lambda: {"holding_object": holding})
        self._arm_pose = types.SimpleNamespace(get_pose=self._pose)

    async def _pose(self):
        return {"x": self.hand[0], "y": self.hand[1], "z": self.hand[2], "pitch_deg": self.pitch}

    async def move_to_home(self, timeout_s=35.0):
        self.calls.append("home")
        self.hand = list(HAND)
        return json.dumps({"status": "ok" if self.home_ok else "error", "error": "Falha ao executar move_to_home"})

    async def arm_move_cartesian(self, dx=0.0, dy=0.0, dz=0.0, timeout_s=35.0):
        self.calls.append(("dx", round(dx, 3)) if dx else ("dz", round(dz, 3)))
        self.hand[0] += dx
        self.hand[2] = max(self.hand[2] + dz, TABLE + self.true_hang)
        return json.dumps({"status": "ok"})

    async def open_gripper(self, timeout_s=5.0):
        self.calls.append("open")
        return json.dumps({"status": "ok"})

    def force(self) -> float:
        return 3.0 + (12.0 if self.hand[2] <= TABLE + self.true_hang + 1e-6 else 0.0)


def _placer(svc: _Svc, pts) -> SurfacePlacer:
    p = SurfacePlacer(svc)
    p._ensure_subs = lambda: None
    p._front_points_body = lambda: (pts, None)
    p._force_now = lambda window_s=0.3: svc.force()
    return p


def _run(p, surface="table", clearance=0.01):
    surface_place._FORCE_SETTLE_S = 0.0
    return json.loads(asyncio.run(p.place(surface, clearance, 35.0)))


def test_finds_table_and_edge():
    m = find_surface(_cloud(edge_x=0.82), "table", (0.70, 0.0), max_z=0.40)
    assert abs(m["surface_z"] - TABLE) < 0.01 and abs(m["edge_x"] - 0.82) < 0.02, m
    assert abs(m["place_x"] - 0.97) < 0.02 and m["occupied_fraction"] < 0.05, m
    print("✓ mesa: z", round(m["surface_z"], 3), "borda", m["edge_x"], "solta em x", round(m["place_x"], 3))


def test_table_from_face_only():
    m = find_surface(_cloud(edge_x=0.82, top=False), "table", (0.70, 0.0), max_z=0.40)
    assert abs(m["surface_z"] - TABLE) < 0.015 and abs(m["edge_x"] - 0.82) < 0.02, m
    assert m["occupied_fraction"] is None, m
    print("✓ só a face da mesa visível: z", round(m["surface_z"], 3), "ocupação desconhecida")


def test_place_with_face_only():
    svc = _Svc(hang=0.06)
    r = _run(_placer(svc, _cloud(edge_x=0.82, top=False)))
    assert r["status"] == "ok" and r["contact"], r
    print("✓ place só com a face: contato em", r["fine_steps"], "passos")


def test_hand_already_over_table_stays():
    m = find_surface(_cloud(edge_x=0.40), "table", (0.70, 0.0), max_z=0.40)
    assert abs(m["place_x"] - 0.70) < 1e-6, m
    print("✓ mão já sobre a mesa: não estende")


def test_floor():
    m = find_surface(_cloud(table=False), "floor", (0.70, 0.0), max_z=0.40)
    assert abs(m["surface_z"] - FLOOR) < 0.01 and m["place_x"] == 0.70, m
    print("✓ chão: z", round(m["surface_z"], 3))


def test_no_table_refused():
    m = find_surface(_cloud(table=False), "table", (0.70, 0.0), max_z=0.40)
    assert "error" in m and "nenhuma mesa" in m["error"], m
    print("✓ sem mesa à frente: recusado")


def test_table_out_of_reach_refused():
    m = find_surface(_cloud(edge_x=1.30), "table", (0.70, 0.0), max_z=0.40)
    assert "error" in m and "longe" in m["error"], m
    print("✓ mesa fora do alcance: recusado")


def test_occupied_spot_refused():
    svc = _Svc()
    r = _run(_placer(svc, _cloud(edge_x=0.82, box=(0.92, 1.02, -0.05, 0.05, TABLE + 0.05))))
    assert r["status"] == "error" and "ocupado" in r["error"], r
    assert "open" not in svc.calls, svc.calls
    print("✓ lugar ocupado: recusado sem abrir o gripper")


def test_place_reaches_descends_and_stops_on_contact():
    svc = _Svc(hang=0.06)
    r = _run(_placer(svc, _cloud(edge_x=0.82)))
    assert r["status"] == "ok" and r["contact"], r
    assert svc.calls[1][0] == "dz" and svc.calls[2][0] == "dx" and abs(svc.calls[2][1] - 0.27) < 0.02, svc.calls
    assert r["fine_steps"] <= 7, r
    print("✓ place: desce, estende", svc.calls[2][1], "m, contato em", r["fine_steps"], "passos, abre")


def test_hang_overestimated_contact_lower():
    svc = _Svc(hang=0.10, true_hang=0.06)  # objeto 4 cm mais curto que o estimado: o contato vem mais baixo
    r = _run(_placer(svc, _cloud(edge_x=0.82)))
    assert r["status"] == "ok" and r["contact"], r
    print("✓ pendurado superestimado: segue descendo até o contato (", r["fine_steps"], "passos)")


def test_stuck_wrist_home_accepted():
    svc = _Svc(home_ok=False, pitch=70.5)
    r = _run(_placer(svc, _cloud(edge_x=0.82)))
    assert r["status"] == "ok", r
    print("✓ punho em 70° na home segurando: aceito")


def test_not_holding_refused():
    r = _run(_placer(_Svc(holding=False), _cloud()), surface="floor")
    assert r["status"] == "error" and "não está segurando" in r["error"], r
    print("✓ sem objeto na garra: recusado")


if __name__ == "__main__":
    tests = [test_finds_table_and_edge, test_table_from_face_only, test_place_with_face_only,
             test_hand_already_over_table_stays, test_floor, test_no_table_refused,
             test_table_out_of_reach_refused, test_occupied_spot_refused,
             test_place_reaches_descends_and_stops_on_contact, test_hang_overestimated_contact_lower,
             test_stuck_wrist_home_accepted, test_not_holding_refused]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"✗ {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passaram.")
    raise SystemExit(1 if failed else 0)
