#!/usr/bin/env python3
"""
Standalone test for SpotPerceptionTool's describe_scene action, using the
local webcam as a stand-in for the Spot hand camera — no ROS2/Spot hardware
needed.

Exercises the real tool code path: only the camera source is faked (a
minimal stand-in exposing get_camera_jpeg_b64(), the same interface
SpotService provides), everything else (SpotPerceptionTool, its prompt
construction, the multimodal message shape) runs unmodified. The resulting
message is then sent through the project's real configured LLM provider
(same build_provider() used by the agent loop and by RoboClawMemory.distill())
to confirm the description/VQA pipeline actually works end to end.

Usage:
  python scripts/test_describe_scene_webcam.py
  python scripts/test_describe_scene_webcam.py --question "What color is the mug?"
  python scripts/test_describe_scene_webcam.py --camera-index 1
  python scripts/test_describe_scene_webcam.py --model gemini/gemini-2.5-flash
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from roboclaw.embodied.spot.tools import SpotPerceptionTool  # noqa: E402


class WebcamService:
    """Minimal stand-in for SpotService — only implements what
    SpotPerceptionTool.describe_scene actually calls."""

    def __init__(self, camera_index: int) -> None:
        self._camera_index = camera_index

    def get_camera_jpeg_b64(self, quality: int = 80) -> str | None:
        cap = cv2.VideoCapture(self._camera_index)
        try:
            if not cap.isOpened():
                return None
            # Discard a few frames — many webcams need a couple to auto-expose.
            for _ in range(5):
                ok, frame = cap.read()
            if not ok or frame is None:
                return None
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                return None
            return base64.b64encode(buf.tobytes()).decode("ascii")
        finally:
            cap.release()


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=None, help="Pergunta específica sobre a cena (VQA)")
    parser.add_argument("--camera-index", type=int, default=0, help="Índice da webcam (cv2.VideoCapture)")
    parser.add_argument("--model", default=None, help="Override do modelo (default: o configurado em ~/.roboclaw/config.json)")
    args = parser.parse_args()

    svc = WebcamService(args.camera_index)
    perc = SpotPerceptionTool(svc)

    print(f"Capturando frame da webcam (index {args.camera_index})...")
    kwargs = {"action": "describe_scene"}
    if args.question:
        kwargs["question"] = args.question
    result = await perc.execute(**kwargs)

    if isinstance(result, str):
        print(f"Erro: {result}")
        return 1

    print(f"Frame capturado ({len(result[1]['image_url']['url'])} chars base64). Prompt:")
    print(f"  {result[0]['text']!r}")
    print()

    from roboclaw.config.loader import load_runtime_config
    from roboclaw.providers.factory import build_provider

    config = load_runtime_config()
    provider = build_provider(config)
    model = args.model or config.agents.defaults.model
    print(f"Chamando {model}...")

    response = await provider.chat_with_retry(
        messages=[{"role": "user", "content": result}], model=model,
    )
    print()
    print("=" * 62)
    print(response.content)
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
