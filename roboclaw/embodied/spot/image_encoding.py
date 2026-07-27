"""
image_encoding.py
==================
Codificação de imagem — verificação visual de tarefa (thesis S3.6.1).

Extraído de service.py: uma função pura sobre uma sensor_msgs/Image, sem
nenhuma dependência de SpotService/ROS2 node — responsabilidade própria
(codec), não orquestração de robô.
"""
from __future__ import annotations

from typing import Any


def encode_rgb_jpeg_b64(img: Any, quality: int = 80) -> str | None:
    """
    Converte uma sensor_msgs/Image (RGB) em JPEG base64 para envio
    multimodal ao LLM. Retorna None se o encoding não for suportado ou os
    dados estiverem incompletos — não é um erro, apenas "sem imagem".
    """
    import base64

    import cv2
    import numpy as np

    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(img.encoding)
    if channels is None or not img.data:
        return None

    arr = np.frombuffer(bytes(img.data), dtype=np.uint8)
    try:
        arr = arr.reshape((img.height, img.step))[:, : img.width * channels]
        arr = arr.reshape((img.height, img.width, channels))
    except ValueError:
        return None

    if img.encoding == "rgb8":
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif img.encoding == "rgba8":
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    elif img.encoding == "mono8":
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    # bgr8 is already what cv2.imencode expects; bgra8 keeps its alpha channel,
    # which cv2 also accepts for JPEG (dropped silently on encode).

    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode()
