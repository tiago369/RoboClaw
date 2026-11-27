"""
test_client.py — testes isolados de SpotServiceClient, sem ROS2/hardware/
servidor HTTP (só __init__ e atributos locais).
cd RoboClaw && python roboclaw/embodied/spot/ros_link/test_client.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.abspath(os.path.dirname(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "../../../.."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from roboclaw.embodied.spot.ros_link.client import SpotServiceClient


def test_pending_verification_flags_default_to_none():
    """Regressão: agent/loop.py e tools.py leem/escrevem
    pending_scene_verification e pending_grasp_verification como atributos
    diretos de self.spot_service/self._svc, esperando o mesmo default de
    SpotService.__init__ (None). SpotServiceClient (usado por
    roboclaw-gateway/roboclaw-cli, o caminho real de produção) nunca
    declarava esses atributos, então qualquer turno que lesse um deles
    antes da primeira escrita (ex: uma conversa que nunca chama
    execute_grasp/go_to_location contra um lugar stale) estourava
    AttributeError — visto na prática em 9/11 trials do bloco 'ambiguous'.
    """
    client = SpotServiceClient()
    assert client.pending_scene_verification is None
    assert client.pending_grasp_verification is None
    print("✓ SpotServiceClient: pending_scene/grasp_verification existem e começam None")


def test_pending_verification_flags_are_settable():
    client = SpotServiceClient()
    client.pending_grasp_verification = "cup"
    client.pending_scene_verification = "kitchen table"
    assert client.pending_grasp_verification == "cup"
    assert client.pending_scene_verification == "kitchen table"
    print("✓ SpotServiceClient: pending_scene/grasp_verification são graváveis (mesmo uso de SpotService)")


def test_relocalize_method_kwarg_reaches_server():
    """Regressão (teste 6 no Spot, 2026-09-25): relocalize(method=...) colidia
    com o parâmetro `method` de _async_rpc/_rpc (nome do método RPC) e todo
    relocalize falhava com "got multiple values for argument 'method'"."""
    import asyncio
    import http.client
    import json

    sent: list[dict] = []

    class _Resp:
        status = 200
        def read(self):
            return json.dumps({"result": {"status": "ok"}}).encode()

    class _Conn:
        def __init__(self, *args, **kwargs): pass
        def request(self, verb, path, body, headers):
            sent.append(json.loads(body))
        def getresponse(self):
            return _Resp()
        def close(self): pass

    real = http.client.HTTPConnection
    http.client.HTTPConnection = _Conn
    try:
        asyncio.run(SpotServiceClient().relocalize(method="global"))
    finally:
        http.client.HTTPConnection = real
    assert sent == [{"method": "relocalize",
                     "args": {"method": "global", "x": None, "y": None, "yaw_deg": None}}]
    print("✓ SpotServiceClient: relocalize(method=...) chega ao servidor sem colidir com o nome do RPC")


def main() -> int:
    tests = [
        test_pending_verification_flags_default_to_none,
        test_pending_verification_flags_are_settable,
        test_relocalize_method_kwarg_reaches_server,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception:
            import traceback
            print(f"✗ {t.__name__}: FAILED")
            traceback.print_exc()
            failed += 1

    print()
    total = len(tests)
    if failed:
        print(f"{failed}/{total} FALHARAM.")
    else:
        print(f"Todos os {total} testes passaram.")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
