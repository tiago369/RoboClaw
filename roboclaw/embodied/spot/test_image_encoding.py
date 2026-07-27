"""Testes de encode_rgb_jpeg_b64 / SpotService.get_camera_jpeg_b64.

Só testa a função pura de codificação (sem rclpy/ROS2) — usa um stub simples
no lugar de um sensor_msgs/Image real, já que a função só acessa
.encoding/.width/.height/.step/.data.
"""
from __future__ import annotations

import base64

import numpy as np
import pytest

from roboclaw.embodied.spot.image_encoding import encode_rgb_jpeg_b64
from roboclaw.embodied.spot.service import SpotService


class _FakeRosImage:
    def __init__(self, width: int, height: int, encoding: str, arr: np.ndarray | None = None):
        self.width = width
        self.height = height
        self.encoding = encoding
        channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}[encoding]
        self.step = width * channels
        if arr is None:
            arr = np.random.randint(0, 255, (height, width, channels), dtype=np.uint8)
        self.data = arr.tobytes()


def test_encode_rgb8_frame_produces_valid_jpeg():
    img = _FakeRosImage(64, 48, "rgb8")
    b64 = encode_rgb_jpeg_b64(img)
    assert b64 is not None
    raw = base64.b64decode(b64)
    assert raw[:2] == b"\xff\xd8"  # JPEG magic bytes


def test_encode_mono8_frame():
    img = _FakeRosImage(32, 32, "mono8")
    b64 = encode_rgb_jpeg_b64(img)
    assert b64 is not None


def test_encode_unsupported_encoding_returns_none():
    img = _FakeRosImage(32, 32, "rgb8")
    img.encoding = "32FC1"  # depth-style encoding, not supported here
    assert encode_rgb_jpeg_b64(img) is None


def test_encode_empty_data_returns_none():
    img = _FakeRosImage(32, 32, "rgb8")
    img.data = b""
    assert encode_rgb_jpeg_b64(img) is None


def test_encode_malformed_dimensions_returns_none():
    img = _FakeRosImage(32, 32, "rgb8")
    img.data = b"\x00" * 10  # far too little data for the declared width/height
    assert encode_rgb_jpeg_b64(img) is None


def test_get_camera_jpeg_b64_returns_none_without_frame():
    svc = SpotService.__new__(SpotService)
    import threading
    svc._cam_lock = threading.Lock()
    svc._latest_rgb = None
    assert svc.get_camera_jpeg_b64() is None


def test_get_camera_jpeg_b64_encodes_latest_frame():
    svc = SpotService.__new__(SpotService)
    import threading
    svc._cam_lock = threading.Lock()
    svc._latest_rgb = _FakeRosImage(64, 64, "bgr8")
    b64 = svc.get_camera_jpeg_b64()
    assert b64 is not None
    assert base64.b64decode(b64)[:2] == b"\xff\xd8"
