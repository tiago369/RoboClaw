"""
server.py — runs inside the `roboclaw-ros-bridge` sidecar (ros:humble-ros-base).

Wraps a single, shared SpotService instance and exposes its whole method
surface over a tiny local HTTP/JSON RPC so the main RoboClaw process (a
different ROS2 distro/Python version — see roboclaw/embodied/spot/ros_link/
__init__.py for why) can drive the real Spot driver without needing a
matching rmw_zenoh_cpp version in-process.

Wire protocol:
    POST /rpc   {"method": "<name>", "args": {...kwargs...}}
    -> 200 {"result": <json-safe value>}
    -> 500 {"error": "<message>"}

`method` is resolved via getattr(service, name): if it's a coroutine
function it's awaited on the service's own asyncio loop; if it's a plain
callable it's called directly; if it's a non-callable attribute (e.g. the
optitrack_ready/optitrack_max_retries properties) its current value is
returned as-is. This one dispatch rule covers every entry in ROUTE_METHODS
without per-method boilerplate.

Run with:
    source /opt/ros/humble/setup.bash && source /opt/grasp_ws/install/setup.bash
    python3 -m roboclaw.embodied.spot.ros_link.server
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from roboclaw.embodied.spot.ros_link.manifest import (
    load_adherence_ok,
    load_optitrack_config,
    load_safety_bounds,
)
from roboclaw.embodied.spot.service import SpotService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [ros_link.server] %(message)s")
logger = logging.getLogger(__name__)

# Every SpotService method/property the main process is allowed to reach.
# Deliberately an allowlist (not "any getattr") so the HTTP surface can't
# reach _ensure_ready()/_init_ros()/private state even if someone guesses
# a method name.
ALLOWED_METHODS = frozenset({
    "move_forward", "move_backward", "move_left", "move_right", "rotate",
    "navigate_to_pose", "localization_status", "relocalize",
    "segment_object", "generate_grasps", "plan_trajectory", "execute_grasp",
    "move_to_home", "move_arm_to_observe", "move_arm_to_carry",
    "open_gripper", "close_gripper", "gripper_state",
    "get_arm_pose", "arm_go_to_pose", "arm_move_cartesian", "arm_rotate_ee",
    "verify_grasp_optitrack",
    "capture_place_target", "capture_held_object", "plan_place", "check_stack", "place_on_surface",
    "get_current_pose", "get_camera_jpeg_b64", "camera_status",
    "optitrack_ready", "optitrack_max_retries",
})


class _RosLoopThread:
    """Owns the asyncio event loop SpotService's async methods run on."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def call(self, service: SpotService, method: str, kwargs: dict):
        attr = getattr(service, method)
        if inspect.iscoroutinefunction(attr):
            # Sem limite fixo aqui: cada método tem seus próprios timeouts
            # (a navegação escala com a distância e pode passar de 120s), e o
            # cliente HTTP limita a espera do lado de quem chamou.
            future = asyncio.run_coroutine_threadsafe(attr(**kwargs), self.loop)
            return future.result()
        if callable(attr):
            return attr(**kwargs)
        return attr  # property value (optitrack_ready, optitrack_max_retries)


def _make_handler(service: SpotService, ros_loop: _RosLoopThread):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            logger.info(fmt, *args)

        def do_POST(self) -> None:
            if self.path != "/rpc":
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                method = body["method"]
                kwargs = body.get("args", {})
                if method not in ALLOWED_METHODS:
                    raise ValueError(f"method not allowed: {method}")
                result = ros_loop.call(service, method, kwargs)
                payload = json.dumps({"result": result}).encode()
                status = 200
            except Exception as exc:  # noqa: BLE001 — reported to caller, not swallowed
                logger.exception("rpc call failed")
                payload = json.dumps({"error": str(exc)}).encode()
                status = 500

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def main() -> None:
    service = SpotService(
        optitrack_config=load_optitrack_config(),
        safety_bounds=load_safety_bounds(),
        adherence_ok=load_adherence_ok(),
    )
    ros_loop = _RosLoopThread()
    port = int(os.environ.get("SPOT_ROS_LINK_PORT", "8765"))

    httpd = ThreadingHTTPServer(("0.0.0.0", port), _make_handler(service, ros_loop))
    logger.info("SpotService ros_link listening on :%d", port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.shutdown()
        httpd.shutdown()


if __name__ == "__main__":
    main()
